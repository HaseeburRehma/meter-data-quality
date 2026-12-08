"""Checks behind the README's statements about BDG2 itself (no injection, nothing tuned here).

1. raw vs cleaned: which cells differ, and how.
2. the frozen rules on the cleaned data, split by rule, with the longest stuck runs.

Input:  data/electricity_raw.csv, data/electricity_cleaned.csv, results/frozen_params.json
Output: results/data_checks.json
"""
import json

import numpy as np
import pandas as pd

import mdq

out = {}
raw = pd.read_csv("data/electricity_raw.csv", index_col=0, parse_dates=True)
cl = pd.read_csv("data/electricity_cleaned.csv", index_col=0, parse_dates=True)
assert raw.shape == cl.shape and (raw.columns == cl.columns).all() and (raw.index == cl.index).all()
r, c = raw.to_numpy(float), cl.to_numpy(float)
both = ~np.isnan(r) & ~np.isnan(c)
rel = np.abs(r - c) / np.maximum(np.abs(r), 1e-12)
out["raw_vs_cleaned"] = {
    "cells": int(r.size),
    "zero_in_raw_nan_in_cleaned": int(((r == 0) & np.isnan(c)).sum()),
    "other_value_in_raw_nan_in_cleaned": int(((r != 0) & ~np.isnan(r) & np.isnan(c)).sum()),
    "nan_in_raw_value_in_cleaned": int((np.isnan(r) & ~np.isnan(c)).sum()),
    "both_present_relative_difference_over_1e-9": int((both & (rel > 1e-9)).sum()),
    "exact_zeros_left_in_cleaned": int((c == 0).sum()),
}
del raw, r

fz = json.load(open("results/frozen_params.json"))
rp = fz["params"]["rules"]["rules"]
big = 10 ** 9
only = {"zero_runs": dict(zero_min=rp["zero_min"], stuck_min=big, spike_k=1e9),
        "stuck_values": dict(zero_min=big, stuck_min=rp["stuck_min"], spike_k=1e9),
        "spikes": dict(zero_min=big, stuck_min=big, spike_k=rp["spike_k"])}
meters = fz["tuning_meters"] + fz["test_meters"]
by_rule = {k: {"hours": 0, "meters": 0} for k in only}
longest = []
for m in meters:
    y = cl[m].to_numpy(float)
    sd = float(np.nanstd(y[:8784]))
    for k, p in only.items():
        f = mdq.rule_flags(y, sd, p)
        by_rule[k]["hours"] += int(f.sum())
        by_rule[k]["meters"] += int(f.any())
        if k == "stuck_values" and f.any():
            s, e = mdq._runs(f)
            j = int(np.argmax(e - s))
            longest.append({"meter": m, "start": str(cl.index[s[j]]), "hours": int(e[j] - s[j]),
                            "median_value": round(float(np.nanmedian(y[s[j]:e[j]])), 4)})
out["frozen_rules_on_cleaned_by_rule"] = by_rule
out["longest_stuck_runs"] = sorted(longest, key=lambda x: -x["hours"])[:5]
json.dump(out, open("results/data_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
