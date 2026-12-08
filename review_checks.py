"""Checks added after the second review (8 Dec 2026). They describe the test set and the near-dead screen;
no frozen result changes.

1. How common are faults in the test data (prevalence of faulty hours)? Precision depends on it.
2. How far above each detector's threshold do the injected spikes sit? (Very easy faults inflate recall.)
3. Does the raw (uncleaned) data contain legitimate zeros? (The zero rule would flag them.)
4. The near-dead screen: how often would the frozen rules fire on the excluded meters' 2017 data?

Output: results/review_checks.json
"""
import json
import pickle

import numpy as np
import pandas as pd

import mdq


def main():
    fz = json.load(open("results/frozen_params.json"))
    test = pickle.load(open(f"data/prepared_seed2_{len(fz['test_meters'])}.pkl", "rb"))
    ext = json.load(open("results/extension.json"))["methods"]
    rp, mp = ext["rules"]["rules"], ext["model"]["detector"]
    out = {}

    # 1. prevalence
    hours = sum((~np.isnan(d["y_fault"])).sum() for d in test)
    out["faulty_hour_share_test"] = round(float(sum(d["truth"].sum() for d in test) / hours), 3)

    # 2. spike size against thresholds
    r_ratio, m_ratio = [], []
    for d in test:
        y = d["y_fault"]
        dd = np.full(len(y), np.nan)
        dd[1:] = np.diff(y)
        spread = (pd.Series(np.abs(dd)).rolling(169, center=True, min_periods=48).median().to_numpy() * 1.4826
                  + 1e-3 * d["sd"] + 1e-9)
        for e in d["events"]:
            if e.kind != "spike":
                continue
            t = e.start
            jump = min(abs(y[t] - y[t - 1]), abs(y[t] - y[t + 1]))
            r_ratio.append(jump / (rp["spike_k"] * spread[t]))
            m_ratio.append(abs(d["z_fault"][t]) / mp["k_point"])
    out["spike_size_over_rule_threshold_median"] = round(float(np.nanmedian(r_ratio)), 1)
    out["spike_size_over_model_threshold_median"] = round(float(np.nanmedian(m_ratio)), 1)

    # 3. legitimate zeros in the raw file (2016-2017), test meters
    raw = pd.read_csv("data/electricity_raw.csv", index_col=0, parse_dates=True, usecols=["timestamp"] + fz["test_meters"])
    zero_share = (raw == 0).mean()
    out["test_meters_with_zeros_in_raw"] = int((zero_share > 0).sum())
    out["test_meters_with_over_1pct_zeros_in_raw"] = int((zero_share > 0.01).sum())

    # 4. excluded near-dead meters: frozen rules on their 2017 data
    cl, site_of, w = mdq.load()
    mdq.select_meters(cl, site_of, w)
    fa = []
    for m in mdq.select_meters.flat_excluded:
        y16, y17 = cl.loc[mdq.TRAIN_YEAR, m].to_numpy(float), cl.loc[mdq.TEST_YEAR, m].to_numpy(float)
        f = mdq.rule_flags(y17, float(np.nanstd(y16)), rp)
        v = ~np.isnan(y17)
        fa.append(f[v].mean())
    fa = np.array(fa)
    out["near_dead_excluded_meters"] = int(len(fa))
    out["near_dead_rules_flag_share_2017_median"] = round(float(np.median(fa)), 3)
    out["near_dead_meters_over_1pct_flagged"] = int((fa > 0.01).sum())
    json.dump(out, open("results/review_checks.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
