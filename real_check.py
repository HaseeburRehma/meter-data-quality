"""What the frozen rules find in BDG2's *published cleaned* electricity data (no injection).
Draws 12 random flagged stretches so a person can judge whether they look like real faults."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mdq

fz = json.load(open("results/frozen_params.json"))
rp = fz["params"]["rules"]["rules"]
cl, site_of, w = mdq.load()
meters = fz["tuning_meters"] + fz["test_meters"]
rng = np.random.default_rng(11)
stats, cases = [], []
for m in meters:
    y = cl[m].to_numpy(float)
    sd = float(np.nanstd(y[:8784]))
    f = mdq.rule_flags(y, sd, rp)
    s, e = mdq._runs(f)
    stats.append((m, int(f.sum()), int((~np.isnan(y)).sum()), len(s)))
    for a, b in zip(s, e):
        cases.append((m, int(a), int(b)))
flag_h = sum(x[1] for x in stats)
valid_h = sum(x[2] for x in stats)
with_flags = sum(1 for x in stats if x[1] > 0)
out = {"meters": len(meters), "meters_with_flags": with_flags, "flagged_hours": flag_h,
       "valid_hours": valid_h, "flagged_share": flag_h / valid_h, "flagged_stretches": len(cases)}
json.dump(out, open("results/real_check.json", "w"), indent=1)
print(out)

pick = [cases[i] for i in rng.choice(len(cases), size=min(12, len(cases)), replace=False)]
fig, axes = plt.subplots(4, 3, figsize=(10, 8))
for ax, (m, a, b) in zip(axes.flat, pick):
    lo, hi = max(0, a - 72), min(len(cl), b + 72)
    seg = cl[m].iloc[lo:hi]
    ax.plot(seg.index, seg.to_numpy(), lw=0.8, color="#4C6A92")
    ax.axvspan(cl.index[a], cl.index[min(b, len(cl) - 1)], color="#C0703A", alpha=0.3)
    ax.set_title(f"{m} ({b - a} h flagged)", fontsize=7)
    ax.tick_params(labelsize=6)
fig.tight_layout()
fig.savefig("results/real_flags_sample.png", dpi=130)
json.dump([dict(meter=m, start=str(cl.index[a]), hours=b - a) for m, a, b in pick],
          open("results/real_flags_sample.json", "w"), indent=1)

# stuck-value examples: the three meters with the largest flagged share (stuck rule only)
big = 10**9
p_stuck = dict(zero_min=big, stuck_min=rp["stuck_min"], spike_k=1e9)
rank = sorted(meters, key=lambda m: -mdq.rule_flags(cl[m].to_numpy(float),
              float(np.nanstd(cl[m].to_numpy(float)[:8784])), p_stuck).mean())[:3]
fig, axes = plt.subplots(3, 1, figsize=(10, 6))
for ax, m in zip(axes, rank):
    y = cl[m].to_numpy(float)
    f = mdq.rule_flags(y, float(np.nanstd(y[:8784])), p_stuck)
    a = int(np.argmax(f)); lo, hi = max(0, a - 24 * 7), min(len(y), a + 24 * 21)
    ax.plot(cl.index[lo:hi], y[lo:hi], lw=0.8, color="#4C6A92")
    ax.fill_between(cl.index[lo:hi], np.nanmin(y[lo:hi]), np.nanmax(y[lo:hi]), where=f[lo:hi],
                    color="#C0703A", alpha=0.25, step="mid")
    ax.set_title(f"{m}: {f.mean():.0%} of hours flagged as stuck", fontsize=8)
    ax.tick_params(labelsize=6)
fig.tight_layout()
fig.savefig("results/real_stuck_examples.png", dpi=130)
