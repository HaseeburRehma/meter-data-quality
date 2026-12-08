"""Tune thresholds on part of LEAD1.0's real labels, test on the rest (added 8 Dec 2026).

lead_score.py showed that settings tuned on injected faults flag too many normal hours on real buildings.
Here every method is tuned on real labels instead, then tested on buildings it never saw.

Fixed before tuning:
- Objective (as in run.py): the most labelled events caught, on the condition that the median tuning building
  has at most 1% of its normal (unlabelled, scored) hours flagged. Ties: fewer false alarms.
- Grids: those of run.py, widened at the edges where the frozen settings landed (lower spike, stuck and point
  thresholds; a window threshold of "off").
- Split 1 (main): within each site, buildings shuffled with seed 7; half to tuning, half to test.
  The test half is scored once.
- Split 2 (new sites): two groups of whole sites, tuned on one and tested on the other, in both directions.
- The frozen settings are scored on the same test buildings, as the comparison.
- Chance level: the same flags moved by one week (168 h).

Input:  data/lead/prepared.pkl (from lead_score.py).  Output: results/lead_tune.json
"""
import itertools
import json

import numpy as np

import mdq
from lead_score import prepare

BUDGET = 0.01
BOOT = 2000
RULE_GRID = [dict(zero_min=z, stuck_min=s, spike_k=k)
             for z, s, k in itertools.product([1, 3, 6], [3, 4, 6, 12, 24], [4, 5, 6, 8, 10, 15, 20])]
DET_GRID = [dict(k_point=kp, k_window=kw)
            for kp, kw in itertools.product([3, 4, 5, 6, 8, 10, 15], [1, 1.5, 2, 3, 4, 6, 1e9])]
METHODS = {"rules": (True, None), "model": (False, "model"), "profile": (False, "profile"),
           "rules+model": (True, "model"), "rules+profile": (True, "profile")}
SITE_GROUPS = [["Bull", "Fox", "Hog", "Panther", "Bear", "Bobcat", "Cockatoo"],
               ["Eagle", "Lamb", "Rat", "Robin", "Gator", "Moose", "Wolf"]]


class Block:
    """All buildings of one set laid end to end, so that one setting is scored with a few array operations."""

    def __init__(self, data):
        self.data = data
        self.n = [len(b["y"]) for b in data]
        self.off = np.r_[0, np.cumsum(self.n)]
        self.scored = np.concatenate([b["scored"] for b in data])
        self.lab = np.concatenate([b["lab"] for b in data])
        self.normal = self.scored & ~self.lab
        self.normal_per_b = np.add.reduceat(self.normal, self.off[:-1])
        s, e = [], []
        for o, b in zip(self.off, data):
            for a, z, _ in b["evs"]:
                s.append(o + max(0, a - 1))
                e.append(o + min(z + 1, len(b["y"])))
        self.s, self.e = np.array(s), np.array(e)
        self.ev_b = np.concatenate([[i] * len(b["evs"]) for i, b in enumerate(data)]).astype(int)

    def flags(self, fn):
        return np.concatenate([fn(b) for b in self.data])

    def score(self, f, chance=False):
        if chance:
            f = np.concatenate([np.roll(f[a:b], 168) for a, b in zip(self.off[:-1], self.off[1:])])
        cs = np.r_[0, np.cumsum(f)]
        hits = (cs[self.e] - cs[self.s]) > 0
        fa_b = np.add.reduceat(f & self.normal, self.off[:-1]) / np.maximum(self.normal_per_b, 1)
        return hits, fa_b


def rule_fn(rp):
    return lambda b: mdq.rule_flags(b["y"], b["sd"], rp)


def det_fn(kind, mp):
    if kind == "model":
        return lambda b: mdq.model_flags(b["y"], b["z"], b["zw"], mp)
    return lambda b: mdq.model_flags(b["y"], b["pz"], b["pza"], mp)  # |z| window for the profile


def tune(block, rules_on, kind):
    rg = RULE_GRID if rules_on else [None]
    dg = DET_GRID if kind else [None]
    zero = np.zeros(block.off[-1], bool)
    rf = [block.flags(rule_fn(p)) if p else zero for p in rg]
    df = [block.flags(det_fn(kind, p)) if p else zero for p in dg]
    best = None
    for (i, rp), (j, mp) in itertools.product(enumerate(rg), enumerate(dg)):
        hits, fa_b = block.score(rf[i] | df[j])
        fa = float(np.median(fa_b))
        if fa <= BUDGET:
            key = (hits.mean(), -fa)
            if best is None or key > best[0]:
                best = (key, rp, mp)
    return best


def evaluate(block, rules_on, kind, rp, mp):
    f = np.zeros(block.off[-1], bool)
    if rules_on:
        f |= block.flags(rule_fn(rp))
    if kind:
        f |= block.flags(det_fn(kind, mp))
    hits, fa_b = block.score(f)
    ch, _ = block.score(f, chance=True)
    fs = f & block.scored
    tp = (fs & block.lab).sum()
    prec = tp / max(fs.sum(), 1)
    rec_h = tp / block.lab.sum()
    hits_b = np.bincount(block.ev_b, weights=hits, minlength=len(block.data))
    return {"event_recall": round(float(hits.mean()), 3), "event_recall_by_chance": round(float(ch.mean()), 3),
            "hour_recall": round(float(rec_h), 3), "precision": round(float(prec), 3),
            "f1": round(float(2 * prec * rec_h / max(prec + rec_h, 1e-9)), 3),
            "false_alarm_median_building": round(float(np.median(fa_b)), 4),
            "buildings_over_1pct_false_alarms": int((fa_b > 0.01).sum())}, hits_b


def boot_diff(hb_a, hb_b, ev_per_b, rng):
    n = len(ev_per_b)
    out = []
    for _ in range(BOOT):
        i = rng.integers(0, n, n)
        out.append((hb_a[i].sum() - hb_b[i].sum()) / ev_per_b[i].sum())
    return [round(float(x), 3) for x in np.percentile(out, [2.5, 97.5])]


def run_split(tune_d, test_d, frozen, label):
    bt, bs = Block(tune_d), Block(test_d)
    ev_b = np.bincount(bs.ev_b, minlength=len(test_d))
    res = {"tuning_buildings": len(tune_d), "test_buildings": len(test_d), "tuning_events": int(len(bt.s)),
           "test_events": int(len(bs.s)), "methods": {}}
    hb = {}
    for name, (rules_on, kind) in METHODS.items():
        best = tune(bt, rules_on, kind)
        test, hb[name] = evaluate(bs, rules_on, kind, best[1], best[2])
        fr, hb[name + " (frozen)"] = evaluate(bs, rules_on, kind, *frozen[name])
        res["methods"][name] = {"settings": {"rules": best[1], "detector": best[2]},
                                "tuning_event_recall": round(float(best[0][0]), 3),
                                "tuning_false_alarm_median_building": round(float(-best[0][1]), 4),
                                "test": test, "test_with_frozen_settings": fr}
        print(label, name, best[1], best[2], test, flush=True)
    rng = np.random.default_rng(0)
    res["test_event_recall_difference_ci95"] = {
        f"{a} minus {b}": boot_diff(hb[a], hb[b], ev_b, rng)
        for a, b in [("rules+model", "rules"), ("rules+profile", "rules"), ("model", "rules"),
                     ("profile", "model"), ("rules+model", "rules+profile"),
                     ("rules+model", "rules+model (frozen)"), ("rules", "rules (frozen)")]}
    return res


def split_by_building(data, seed=7):
    """Within each site, buildings shuffled; half to tuning, half to test (odd counts: the extra one at random)."""
    rng = np.random.default_rng(seed)
    tune_d, test_d = [], []
    for site in sorted({b["site"] for b in data}):
        bs = [b for b in data if b["site"] == site]
        order = rng.permutation(len(bs))
        half = len(bs) // 2 + (len(bs) % 2) * int(rng.integers(0, 2))
        tune_d += [bs[i] for i in order[:half]]
        test_d += [bs[i] for i in order[half:]]
    return tune_d, test_d


def main():
    data, _ = prepare()
    fz = json.load(open("results/frozen_params.json"))["params"]
    ext = json.load(open("results/extension.json"))["methods"]
    frozen = {"rules": (fz["rules"]["rules"], None), "model": (None, fz["model"]["model"]),
              "rules+model": (fz["hybrid"]["rules"], fz["hybrid"]["model"]),
              "profile": (None, ext["profile_abs_window"]["detector"]),
              "rules+profile": (ext["rules+profile_abs_window"]["rules"], ext["rules+profile_abs_window"]["detector"])}
    out = {"note": __doc__.strip().splitlines()[0], "objective": "max event recall, median-building false alarms <= 1%"}
    # split 1: half of each site's buildings
    tune_d, test_d = split_by_building(data)
    out["split_by_building"] = run_split(tune_d, test_d, frozen, "buildings")
    # split 2: whole sites, both directions
    groups = [[b for b in data if b["site"] in g] for g in SITE_GROUPS]
    assert sum(map(len, groups)) == len(data)
    out["split_by_site"] = {"group_A_sites": SITE_GROUPS[0], "group_B_sites": SITE_GROUPS[1],
                            "tune_A_test_B": run_split(groups[0], groups[1], frozen, "A->B"),
                            "tune_B_test_A": run_split(groups[1], groups[0], frozen, "B->A")}
    json.dump(out, open("results/lead_tune.json", "w"), indent=1)


if __name__ == "__main__":
    main()
