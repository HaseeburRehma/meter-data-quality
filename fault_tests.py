"""Two fault tests the injected set was missing (added 8 Dec 2026). The main frozen result is not changed.

1. Ramp-shaped drift. The main test's drift is a step: the level jumps by 25-60% at once and stays there. Real
   drift (a sensor ageing, a current transformer slowly failing) often creeps in. Here the same drifts are injected
   twice into the 200 test meters' clean 2017 readings, at the same places and to the same final level: once as a
   step and once as a ramp that starts at the normal level and reaches the final level at the end. The frozen
   settings of each method (no re-tuning) are scored on both, new flags only. For ramps caught, it also reports how
   far into the ramp the first flag came and how far off the level was by then.

2. Time shift, seen only by a 24-hour window. In the follow-up experiment, averaging the SIZE of the model's errors
   over 24 hours (instead of the signed errors, which cancel for a time shift) changed nothing, because tuning let
   the one-hour check do the work. Here the window check works alone: only time shifts are injected, and each
   window (signed or size) is tuned by itself on the 60 tuning meters, under the same false-alarm limits, then
   applied once to the 200 test meters.

Input:  data/prepared_seed{1,2}_*.pkl (from run.py), results/frozen_params.json
Output: results/fault_tests.json
"""
import json

import numpy as np
import pandas as pd

import mdq
from run import BUDGET

GRID = [round(float(k), 2) for k in np.arange(1, 8.01, 0.25)]  # the same fine grid for both windows
LIMITS = [0.005, BUDGET, 0.02, 0.05]


def place(y, rng, lengths, n=2, gap=48):
    """Start and length of n non-overlapping faults, placed as mdq.inject places them."""
    busy = np.zeros(len(y), bool)
    out = []
    for _ in range(n):
        for _attempt in range(200):
            L = int(rng.integers(lengths[0], lengths[1] + 1))
            s = int(rng.integers(170, len(y) - L - 1))
            lo, hi = max(0, s - gap), min(len(y), s + L + gap)
            if busy[lo:hi].any() or np.isnan(y[s:s + L]).mean() > 0.1 or np.isnan(y[s - 1]):
                continue
            busy[lo:hi] = True
            out.append(mdq.Event("drift", s, L))
            break
    return out


def drift_pair(y, rng):
    """The same drifts as a step and as a ramp (same places, same final level)."""
    step, ramp = y.copy(), y.copy()
    evs = place(y, rng, (168, 504))
    finals = []
    for e in evs:
        f = rng.uniform(1.3, 1.6) if rng.random() < 0.5 else rng.uniform(0.55, 0.75)
        sl = slice(e.start, e.start + e.length)
        step[sl] = y[sl] * f
        ramp[sl] = y[sl] * (1 + (f - 1) * np.arange(1, e.length + 1) / e.length)
        finals.append(f)
    return step, ramp, evs, finals


def shifted(y, rng):
    out = y.copy()
    evs = place(y, rng, (72, 168))
    for e in evs:
        e.kind = "shift"
        h = int(rng.integers(3, 7))
        out[e.start:e.start + e.length] = y[e.start - h:e.start + e.length - h]
    return out, evs


def flags(method, y, sd, z, zw, fz):
    p = fz["params"][method]
    f = np.zeros(len(y), bool)
    if p["rules"]:
        f |= mdq.rule_flags(y, sd, p["rules"])
    if p["model"]:
        f |= mdq.model_flags(y, z, zw, p["model"])
    return f


def ramp_test(data, fz):
    rows, delays = [], []
    for i, d in enumerate(data):
        pred, scale = mdq.expected_from_prepared(d)
        rng = np.random.default_rng([2, i, 7])
        step, ramp, evs, finals = drift_pair(d["y_clean"], rng)
        zc, zwc = d["z_clean"], d["zw_clean"]
        for method in ("rules", "model", "hybrid"):
            fc = flags(method, d["y_clean"], d["sd"], zc, zwc, fz)
            for shape, y in (("step", step), ("ramp", ramp)):
                z, zw = mdq.model_scores(y, pred, scale)
                new = flags(method, y, d["sd"], z, zw, fz) & ~fc
                for e, f in zip(evs, finals):
                    hit = mdq.event_hit(new, e)
                    rows.append(dict(meter=d["meter"], method=method, shape=shape, hit=hit))
                    if hit and shape == "ramp" and method == "hybrid":
                        first = int(np.flatnonzero(new[max(0, e.start - 1):e.start + e.length + 1])[0]) - (e.start > 0)
                        first = min(max(first, 0), e.length - 1)
                        delays.append(dict(share_of_ramp=(first + 1) / e.length,
                                           level_off_pct=100 * abs(f - 1) * (first + 1) / e.length))
    R = pd.DataFrame(rows)
    rec = R.groupby(["method", "shape"]).hit.mean().unstack().round(3).to_dict("index")
    per = R[R.method == "hybrid"].groupby(["meter", "shape"]).hit.agg(["sum", "count"]).unstack()
    rng = np.random.default_rng(7)
    k = len(per)
    diffs = []
    for _ in range(2000):
        j = rng.integers(0, k, k)
        s = per.iloc[j].sum()
        diffs.append(s[("sum", "ramp")] / s[("count", "ramp")] - s[("sum", "step")] / s[("count", "step")])
    D = pd.DataFrame(delays)
    return {"drifts": int(len(R) // 6), "recall_new_flags_only": rec,
            "hybrid_ramp_minus_step_ci95": [round(float(np.percentile(diffs, q)), 3) for q in (2.5, 97.5)],
            "hybrid_ramps_caught_first_flag_median_share_of_ramp": round(float(D.share_of_ramp.median()), 2),
            "hybrid_ramps_caught_level_off_at_first_flag_median_pct": round(float(D.level_off_pct.median()), 1)}


def window_scores(d, rng_seed, i):
    pred, scale = mdq.expected_from_prepared(d)
    ys, evs = shifted(d["y_clean"], np.random.default_rng([rng_seed, i, 8]))
    out = {"events": evs, "valid": ~np.isnan(d["y_clean"])}
    for which, y in (("clean", d["y_clean"]), ("fault", ys)):
        z = pd.Series((y - pred) / scale)
        out[f"signed_{which}"] = np.abs(np.nan_to_num(z.rolling(24, center=True, min_periods=12).mean().to_numpy()))
        out[f"size_{which}"] = np.nan_to_num(z.abs().rolling(24, center=True, min_periods=12).mean().to_numpy())
    return out


def window_score(S, kind, k, per_building=False):
    hits, n, fa = [], [], []
    for s in S:
        fc = s["valid"] & (s[f"{kind}_clean"] > k)
        ff = s["valid"] & (s[f"{kind}_fault"] > k)
        new = ff & ~fc
        hits.append(sum(mdq.event_hit(new, e) for e in s["events"]))
        n.append(len(s["events"]))
        fa.append(fc[s["valid"]].mean())
    if per_building:
        return np.array(hits), np.array(n)
    return sum(hits) / sum(n), float(np.median(fa))


def window_test(tune_d, test_d):
    St = [window_scores(d, 1, i) for i, d in enumerate(tune_d)]
    Ss = [window_scores(d, 2, i) for i, d in enumerate(test_d)]
    out = {}
    for kind in ("signed", "size"):
        tuned = [(k, *window_score(St, kind, k)) for k in GRID]
        res = {}
        for lim in LIMITS:
            ok = [t for t in tuned if t[2] <= lim]
            if not ok:
                res[f"{lim:.1%}"] = None
                continue
            k = max(ok, key=lambda t: (t[1], -t[2]))[0]
            r, fa = window_score(Ss, kind, k)
            res[f"{lim:.1%}"] = {"threshold": k, "test_shift_recall": round(r, 3), "test_false_alarm_median_building": round(fa, 4)}
        out[kind] = res
    # size minus signed at the main limit, paired over test buildings
    (hs, n), (hg, _) = [window_score(Ss, kind, out[kind][f"{BUDGET:.1%}"]["threshold"], True) for kind in ("size", "signed")]
    rng = np.random.default_rng(7)
    diffs = []
    for _ in range(2000):
        j = rng.integers(0, len(n), len(n))
        diffs.append((hs[j].sum() - hg[j].sum()) / n[j].sum())
    out[f"size_minus_signed_at_{BUDGET:.1%}_ci95"] = [round(float(np.percentile(diffs, q)), 3) for q in (2.5, 97.5)]
    out["shifts"] = int(n.sum())
    return out


def main():
    fz = json.load(open("results/frozen_params.json"))
    tune_d = mdq.load_prepared(1, len(fz["tuning_meters"]))
    test_d = mdq.load_prepared(2, len(fz["test_meters"]))
    assert [d["meter"] for d in test_d] == fz["test_meters"]
    out = {"note": __doc__.strip().splitlines()[0],
           "ramp_vs_step_drift_frozen_settings": ramp_test(test_d, fz),
           "time_shift_window_only": window_test(tune_d, test_d)}
    json.dump(out, open("results/fault_tests.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
