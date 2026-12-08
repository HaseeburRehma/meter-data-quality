"""Follow-up experiment added after the second review (8 Dec 2026). The main frozen result is not changed.

The review raised two points about the learned model:
1. Its 24-hour window averages SIGNED residuals. A time shift keeps the day's energy the same, so the signed
   errors cancel and the window can't see it. Averaging |z| instead keeps them.
2. Much of its value may come from having any expected value at all. A plain profile (median by weekday x hour
   from 2016, no weather, no machine learning) tests that.

Every method here is tuned again on the 60 tuning meters only, on the stricter score (a fault counts only if a
flag appears in its window that is not there on the clean series), under the same budget (median building at
most 1% of normal hours flagged), then applied once to the 200 test meters.

Input:  data/prepared_seed{1,2}_*.pkl (from run.py), the BDG2 files, results/frozen_params.json
Output: results/extension.json
"""
import itertools
import json
import pickle

import numpy as np
import pandas as pd

import mdq
from run import BUDGET, MODEL_GRID, RULE_GRID

ABS_GRID = [dict(k_point=kp, k_window=kw) for kp, kw in itertools.product([5, 6, 8, 10, 15, 20], [1.5, 2, 2.5, 3, 4, 6])]


def profile_scores(y16, idx16, idx17, y17_list):
    """Weekday x hour median profile from 2016; residual scale from out-of-quarter profiles (robust MAD)."""
    s = pd.Series(y16, index=idx16)
    key16 = idx16.day_of_week * 24 + idx16.hour
    q = (idx16.month - 1) // 3
    res = []
    for b in range(4):
        prof = s[q != b].groupby(key16[q != b]).median()
        res.append((s[q == b] - prof.reindex(key16[q == b]).to_numpy()).to_numpy())
    r = np.concatenate(res)
    r = r[~np.isnan(r)]
    scale = max(1.4826 * np.median(np.abs(r - np.median(r))), 1e-9)
    pred = s.groupby(key16).median().reindex(idx17.day_of_week * 24 + idx17.hour).to_numpy()
    return [(y - pred) / scale for y in y17_list]


def windows(z):
    zs = pd.Series(z)
    return (zs.rolling(24, center=True, min_periods=12).mean().to_numpy(),
            zs.abs().rolling(24, center=True, min_periods=12).mean().to_numpy())


def add_scores(data, cl):
    idx16, idx17 = cl.loc[mdq.TRAIN_YEAR].index, cl.loc[mdq.TEST_YEAR].index
    for d in data:
        y16 = cl.loc[idx16, d["meter"]].to_numpy(float)
        d["pz_clean"], d["pz_fault"] = profile_scores(y16, idx16, idx17, [d["y_clean"], d["y_fault"]])
        for src in ("z", "pz"):
            for which in ("clean", "fault"):
                signed, absolute = windows(d[f"{src}_{which}"])
                d[f"{src}w_{which}"], d[f"{src}a_{which}"] = signed, absolute


def det_flags(d, kind, p, which):
    """kind: model | model_abs | profile | profile_abs."""
    src = "z" if kind.startswith("model") else "pz"
    win = f"{src}a" if kind.endswith("_abs") else f"{src}w"
    return mdq.model_flags(d[f"y_{which}"], d[f"{src}_{which}"], d[f"{win}_{which}"], p)


def score(data, ff_list, fc_list):
    """Mean new-flags-only event recall over the five types, median-building false alarms, per-type recall."""
    hits = {k: 0 for k in mdq.FAULT_TYPES}
    n = {k: 0 for k in mdq.FAULT_TYPES}
    fa = []
    for d, ff, fc in zip(data, ff_list, fc_list):
        new = ff & ~fc
        for e in d["events"]:
            n[e.kind] += 1
            hits[e.kind] += mdq.event_hit(new, e)
        valid = ~np.isnan(d["y_clean"])
        fa.append(fc[valid].mean())
    rec = {k: hits[k] / n[k] for k in mdq.FAULT_TYPES}
    return float(np.mean(list(rec.values()))), float(np.median(fa)), rec


def tune(data, rules_on, kind):
    rgrid = RULE_GRID if rules_on else [None]
    dgrid = [None] if kind is None else (ABS_GRID if kind.endswith("_abs") else MODEL_GRID)
    zero = [np.zeros(len(d["y_clean"]), bool) for d in data]
    rc = {i: ([mdq.rule_flags(d["y_fault"], d["sd"], rp) for d in data],
              [mdq.rule_flags(d["y_clean"], d["sd"], rp) for d in data]) if rp else (zero, zero)
          for i, rp in enumerate(rgrid)}
    dc = {j: ([det_flags(d, kind, mp, "fault") for d in data], [det_flags(d, kind, mp, "clean") for d in data])
          if mp else (zero, zero) for j, mp in enumerate(dgrid)}
    best = None
    for (i, rp), (j, mp) in itertools.product(enumerate(rgrid), enumerate(dgrid)):
        ff = [a | b for a, b in zip(rc[i][0], dc[j][0])]
        fc = [a | b for a, b in zip(rc[i][1], dc[j][1])]
        mean, fa, _ = score(data, ff, fc)
        if fa <= BUDGET and (best is None or mean > best[0]):
            best = (mean, rp, mp)
    return best


def apply(data, rules_on, kind, rp, mp):
    ff, fc = [], []
    for d in data:
        f1 = mdq.rule_flags(d["y_fault"], d["sd"], rp) if rules_on else np.zeros(len(d["y_clean"]), bool)
        c1 = mdq.rule_flags(d["y_clean"], d["sd"], rp) if rules_on else np.zeros(len(d["y_clean"]), bool)
        if kind:
            f1 = f1 | det_flags(d, kind, mp, "fault")
            c1 = c1 | det_flags(d, kind, mp, "clean")
        ff.append(f1)
        fc.append(c1)
    return ff, fc


def main():
    fz = json.load(open("results/frozen_params.json"))
    cl, _, _ = mdq.load()
    tune_d = pickle.load(open(f"data/prepared_seed1_{len(fz['tuning_meters'])}.pkl", "rb"))
    test_d = pickle.load(open(f"data/prepared_seed2_{len(fz['test_meters'])}.pkl", "rb"))
    assert [d["meter"] for d in tune_d] == fz["tuning_meters"] and [d["meter"] for d in test_d] == fz["test_meters"]
    add_scores(tune_d, cl)
    add_scores(test_d, cl)
    methods = {"rules": (True, None), "model": (False, "model"), "model_abs_window": (False, "model_abs"),
               "profile": (False, "profile"), "profile_abs_window": (False, "profile_abs"),
               "rules+model": (True, "model"), "rules+model_abs_window": (True, "model_abs"),
               "rules+profile_abs_window": (True, "profile_abs")}
    out = {"note": __doc__.strip().splitlines()[0], "methods": {}}
    for name, (rules_on, kind) in methods.items():
        b = tune(tune_d, rules_on, kind)
        ff, fc = apply(test_d, rules_on, kind, b[1], b[2])
        mean, fa, rec = score(test_d, ff, fc)
        out["methods"][name] = {"rules": b[1], "detector": b[2], "tuning_mean_recall": round(b[0], 3),
                                "test_mean_recall": round(mean, 3), "test_false_alarm_median_building": round(fa, 4),
                                "test_recall": {k: round(v, 3) for k, v in rec.items()}}
        print(name, out["methods"][name], flush=True)
    json.dump(out, open("results/extension.json", "w"), indent=1)


if __name__ == "__main__":
    main()
