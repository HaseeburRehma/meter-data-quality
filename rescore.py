"""Second scoring of the test run, added after review (8 Dec 2026). It does not re-tune anything.

The main score counts a fault as caught if ANY flag falls in its window. Long faults (drift up to 504 h, shift up
to 168 h) can then be "caught" by flags that would have been there anyway. This script measures that and rescores:
- chance: the share of fault windows hit by the method's flags on the UN-injected series (pure background);
- new flags only: a fault counts as caught only if a flag appears in its window that is NOT there on the clean series.
It also gives a paired bootstrap interval for the mean over the five fault types, and how false alarms spread
over the test buildings.

Input:  results/frozen_params.json, data/prepared_seed2_200.pkl (written by `run.py test`)
Output: results/rescore.json
"""
import json
import pickle

import numpy as np

import mdq
from run import flags_for

fz = json.load(open("results/frozen_params.json"))
data = pickle.load(open(f"data/prepared_seed2_{len(fz['test_meters'])}.pkl", "rb"))
assert [d["meter"] for d in data] == fz["test_meters"], "cache does not match the frozen test meters"
METHODS = ["rules", "model", "hybrid"]


def hits(flag, events, tol=1):
    """Per event: hit (0/1)."""
    return np.array([mdq.event_hit(flag, e, tol) for e in events], int)


per = {m: {"any": [], "chance": [], "new": [], "fa": []} for m in METHODS}
kinds = []  # event kind per (meter, event), same order for every method
for d in data:
    kinds.append([e.kind for e in d["events"]])
    for m in METHODS:
        p = fz["params"][m]
        ff = flags_for(m, d, p["rules"], p["model"], faulty=True)
        fc = flags_for(m, d, p["rules"], p["model"], faulty=False)
        per[m]["any"].append(hits(ff, d["events"]))
        per[m]["chance"].append(hits(fc, d["events"]))
        per[m]["new"].append(hits(ff & ~fc, d["events"]))
        valid = ~np.isnan(d["y_clean"])
        per[m]["fa"].append(fc[valid].mean())


def recall_table(arrs, idx=None):
    """Recall per fault type and mean over types, pooled over the meters in idx."""
    idx = range(len(arrs)) if idx is None else idx
    out = {}
    for k in mdq.FAULT_TYPES:
        num = sum(int(arrs[i][[j for j, kk in enumerate(kinds[i]) if kk == k]].sum()) for i in idx)
        den = sum(sum(1 for kk in kinds[i] if kk == k) for i in idx)
        out[k] = num / den
    out["mean"] = float(np.mean([out[k] for k in mdq.FAULT_TYPES]))
    return out


res = {"note": "added after review; the frozen settings and the main test result are unchanged"}
for score in ["any", "chance", "new"]:
    res[score] = {m: {k: round(v, 3) for k, v in recall_table(per[m][score]).items()} for m in METHODS}

rng = np.random.default_rng(7)
n = len(data)
boot = {f"{b}-{a}": [] for a, b in [("rules", "hybrid"), ("model", "hybrid"), ("rules", "model")]}
for score in ["any", "new"]:
    diffs = {k: [] for k in boot}
    for _ in range(2000):
        i = rng.integers(0, n, n)
        mean = {m: recall_table(per[m][score], i)["mean"] for m in METHODS}
        for k in diffs:
            b, a = k.split("-")
            diffs[k].append(mean[b] - mean[a])
    res[f"ci_mean_recall_diff_{score}"] = {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]
                                           for k, v in diffs.items()}

res["false_alarms_per_building"] = {
    m: {"median": round(float(np.median(per[m]["fa"])), 4), "p90": round(float(np.percentile(per[m]["fa"], 90)), 4),
        "buildings_over_1pct": int(sum(x > 0.01 for x in per[m]["fa"])),
        "buildings_over_10pct": int(sum(x > 0.10 for x in per[m]["fa"]))} for m in METHODS}

# spike: how many buildings differ between rules and rules + model (the bootstrap interval rests on these)
sp = [(per["hybrid"]["any"][i][[j for j, k in enumerate(kinds[i]) if k == "spike"]].sum(),
       per["rules"]["any"][i][[j for j, k in enumerate(kinds[i]) if k == "spike"]].sum()) for i in range(n)]
res["spike_buildings_hybrid_better"] = int(sum(h > r for h, r in sp))
res["spike_buildings_rules_better"] = int(sum(r > h for h, r in sp))

json.dump(res, open("results/rescore.json", "w"), indent=1)
print(json.dumps(res, indent=1))
