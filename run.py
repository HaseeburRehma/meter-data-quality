"""Run the comparison. Step 1 tunes thresholds on tuning meters only and freezes them;
step 2 applies the frozen thresholds once to the test meters."""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")  # small models: threads only add overhead
import itertools
import json
import sys
import time

import numpy as np
import pandas as pd

import mdq

FROZEN_SHA256 = "4483c3f6d0de00da1cacb3f794d4165ca0445cb5180d5f589103faa3fe5814a8"  # results/frozen_params.json
BUDGET = 0.01  # on the median building, a method may flag at most 1% of normal (un-injected) hours
RULE_GRID = [dict(zero_min=z, stuck_min=s, spike_k=k)
             for z, s, k in itertools.product([1, 3, 6], [6, 12, 24, 48], [8, 10, 15, 20, 30])]
MODEL_GRID = [dict(k_point=kp, k_window=kw)
              for kp, kw in itertools.product([5, 6, 8, 10, 15, 20], [2, 2.5, 3, 4, 6, 8])]


def prepare(meters, cl, site_of, w, seed):
    """Fit models on 2016, inject faults into 2017, precompute model scores (cached in data/)."""
    import os
    import pickle
    path = f"data/prepared_seed{seed}_{len(meters)}.pkl"
    if os.path.exists(path):
        cached = pickle.load(open(path, "rb"))
        if [d["meter"] for d in cached] == list(meters):
            return cached
    out = _prepare(meters, cl, site_of, w, seed)
    pickle.dump(out, open(path, "wb"))
    return out


def _prepare(meters, cl, site_of, w, seed):
    out = []
    for i, m in enumerate(meters):
        y = cl[m]
        idx16, idx17 = cl.loc[mdq.TRAIN_YEAR].index, cl.loc[mdq.TEST_YEAR].index
        wx = mdq.site_weather(w, site_of[m], cl.index)
        X = mdq.calendar_features(cl.index, wx)
        y16 = y.loc[idx16].to_numpy(float)
        y17 = y.loc[idx17].to_numpy(float)
        sd = float(np.nanstd(y16))
        model, scale = mdq.fit_model(y16, X.loc[idx16], seed=0)
        pred = model.predict(X.loc[idx17])
        rng = np.random.default_rng([seed, i])
        yf, truth, events = mdq.inject(y17, sd, rng)
        zc, zwc = mdq.model_scores(y17, pred, scale)
        zf, zwf = mdq.model_scores(yf, pred, scale)
        out.append(dict(meter=m, sd=sd, y_clean=y17, y_fault=yf, truth=truth, events=events,
                        z_clean=zc, zw_clean=zwc, z_fault=zf, zw_fault=zwf))
    return out


def flags_for(method, d, rp, mp, faulty):
    y = d["y_fault"] if faulty else d["y_clean"]
    z, zw = (d["z_fault"], d["zw_fault"]) if faulty else (d["z_clean"], d["zw_clean"])
    f = np.zeros(len(y), bool)
    if method in ("rules", "hybrid"):
        f |= mdq.rule_flags(y, d["sd"], rp)
    if method in ("model", "hybrid"):
        f |= mdq.model_flags(y, z, zw, mp)
    return f


def evaluate(method, data, rp, mp):
    rows = []
    for d in data:
        ff = flags_for(method, d, rp, mp, faulty=True)
        fc = flags_for(method, d, rp, mp, faulty=False)
        r = mdq.score_meter(ff, d["truth"], d["events"], fc, ~np.isnan(d["y_clean"]))
        r["meter"] = d["meter"]
        rows.append(r)
    return pd.DataFrame(rows)


def summary(df):
    s = {"false_alarm_rate_clean": df.clean_flags.sum() / df.clean_hours.sum(),
         "false_alarm_median_building": float((df.clean_flags / df.clean_hours).median()),
         "precision": df.tp.sum() / max(1, df.tp.sum() + df.fp.sum())}
    for k in mdq.FAULT_TYPES:
        s[f"{k}_event_recall"] = df[f"{k}_hits"].sum() / df[f"{k}_events"].sum()
        s[f"{k}_hour_recall"] = df[f"{k}_hours_hit"].sum() / max(1, df[f"{k}_hours"].sum())
    s["mean_event_recall"] = np.mean([s[f"{k}_event_recall"] for k in mdq.FAULT_TYPES])
    return s


def tune(method, data):
    """Most useful setting (highest mean event recall) within the false-alarm budget.
    Flags for each rule and model setting are computed once and combined (cache)."""
    best = None
    rgrid = RULE_GRID if method in ("rules", "hybrid") else [None]
    mgrid = MODEL_GRID if method in ("model", "hybrid") else [None]
    zero = [(np.zeros(len(d["y_clean"]), bool),) * 2 for d in data]
    rcache = {i: ([(mdq.rule_flags(d["y_fault"], d["sd"], rp), mdq.rule_flags(d["y_clean"], d["sd"], rp))
                   for d in data] if rp else zero) for i, rp in enumerate(rgrid)}
    mcache = {j: ([(mdq.model_flags(d["y_fault"], d["z_fault"], d["zw_fault"], mp),
                    mdq.model_flags(d["y_clean"], d["z_clean"], d["zw_clean"], mp)) for d in data]
                  if mp else zero) for j, mp in enumerate(mgrid)}
    for (i, rp), (j, mp) in itertools.product(enumerate(rgrid), enumerate(mgrid)):
        rows = []
        for d, (rf, rc), (mf, mc) in zip(data, rcache[i], mcache[j]):
            rows.append(mdq.score_meter(rf | mf, d["truth"], d["events"], rc | mc,
                                        ~np.isnan(d["y_clean"])))
        s = summary(pd.DataFrame(rows))
        if s["false_alarm_median_building"] > BUDGET:
            continue
        key = (s["mean_event_recall"], s["precision"])
        if best is None or key > best[0]:
            best = (key, rp, mp, s)
    return best


def bootstrap_diff(a, b, col_hits, col_events, n=2000, seed=7):
    """95% interval for recall(b) - recall(a), resampling meters."""
    rng = np.random.default_rng(seed)
    k = len(a)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, k, k)
        ra = a[col_hits].to_numpy()[i].sum() / a[col_events].to_numpy()[i].sum()
        rb = b[col_hits].to_numpy()[i].sum() / b[col_events].to_numpy()[i].sum()
        diffs.append(rb - ra)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    if sys.argv[1:] not in (["tune"], ["test"]):
        raise SystemExit("usage: python run.py tune   (then)   python run.py test")
    t0 = time.time()
    cl, site_of, w = mdq.load()
    tune_m, test_m, n_ok = mdq.select_meters(cl, site_of, w)
    assert not set(tune_m) & set(test_m)
    print(f"eligible meters {n_ok}; tuning {len(tune_m)}; test {len(test_m)}", flush=True)

    if sys.argv[1:] == ["tune"]:
        data = prepare(tune_m, cl, site_of, w, seed=1)
        frozen = {}
        for method in ["rules", "model", "hybrid"]:
            b = tune(method, data)
            frozen[method] = {"rules": b[1], "model": b[2], "tuning_summary": b[3]}
            print(method, b[1], b[2], {k: round(v, 3) for k, v in b[3].items()}, flush=True)
        json.dump({"budget": BUDGET, "tuning_meters": tune_m, "test_meters": test_m,
                   "eligible": n_ok, "flat_excluded": len(mdq.select_meters.flat_excluded), "params": frozen}, open("results/frozen_params.json", "w"),
                  indent=1, default=float)
    elif sys.argv[1:] == ["test"]:
        import hashlib
        raw = open("results/frozen_params.json", "rb").read()
        assert hashlib.sha256(raw).hexdigest() == FROZEN_SHA256, "frozen settings changed since they were locked"
        fz = json.loads(raw)
        assert fz["test_meters"] == test_m, "meter split changed since tuning"
        data = prepare(test_m, cl, site_of, w, seed=2)
        res, per = {}, {}
        for method in ["rules", "model", "hybrid"]:
            p = fz["params"][method]
            per[method] = evaluate(method, data, p["rules"], p["model"])
            per[method].to_csv(f"results/test_per_meter_{method}.csv", index=False)
            res[method] = summary(per[method])
        ci = {}
        for k in mdq.FAULT_TYPES:
            for a, b in [("rules", "model"), ("rules", "hybrid")]:
                ci[f"{k}:{b}-{a}"] = bootstrap_diff(per[a], per[b], f"{k}_hits", f"{k}_events")
        json.dump({"summary": res, "ci_event_recall_diff": ci}, open("results/test_results.json", "w"),
                  indent=1, default=float)
        print(pd.DataFrame(res).round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
