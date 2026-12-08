"""Compare the methods at equal false-alarm rates (added 8 Dec 2026).

Every earlier comparison used one false-alarm limit (median building at most 1% of normal hours flagged), and the
methods then landed at different rates, so a method that flags more could look better partly for that reason.
Here each method is tuned at a ladder of limits and tested on buildings it never saw, giving a curve of
"faults caught" against "false alarms" for each method, on both test sets:

- Injected faults: tuned on the 60 tuning meters, tested on the 200 test meters (2017), scored as mean recall over
  the five fault types, counting only new flags (as rescore.py / extension.py).
- Real faults: LEAD1.0 labels (2016), the building-level split of lead_tune.py (half of each site), scored as the
  share of labelled events caught (as lead_score.py).

At each limit, the setting with the most faults caught on the tuning buildings within the limit is chosen
(ties: fewer false alarms), from the grids of lead_tune.py. A method with no setting within a limit gets no point.
The x value plotted is the false-alarm rate the setting reaches on the test buildings.

Output: results/equal_fa.json, results/equal_fa.png, results/equal_fa.svg
"""
import itertools
import json
import os
import pickle

os.environ.setdefault("OMP_NUM_THREADS", "1")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import mdq
from extension import add_scores, det_flags
from lead_score import prepare
from lead_tune import DET_GRID, METHODS, RULE_GRID, Block, det_fn, evaluate, rule_fn, split_by_building

BUDGETS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]
BOOT = 2000
PAIRS = [("rules+model", "rules"), ("rules+profile", "rules"), ("rules+model", "rules+profile")]


def pick(table, budget):
    ok = [t for t in table if t[1] <= budget]
    return max(ok, key=lambda t: (t[0], -t[1])) if ok else None


# ---------------------------------------------------------------- real faults (LEAD1.0)
def lead_part():
    data, _ = prepare()
    tune_d, test_d = split_by_building(data)
    bt, bs = Block(tune_d), Block(test_d)
    ev_b = np.bincount(bs.ev_b, minlength=len(test_d))
    out, hb = {}, {}
    for name, (rules_on, kind) in METHODS.items():
        rg, dg = (RULE_GRID if rules_on else [None]), (DET_GRID if kind else [None])
        zero = np.zeros(bt.off[-1], bool)
        rf = [bt.flags(rule_fn(p)) if p else zero for p in rg]
        df = [bt.flags(det_fn(kind, p)) if p else zero for p in dg]
        table = []
        for (i, rp), (j, mp) in itertools.product(enumerate(rg), enumerate(dg)):
            hits, fa_b = bt.score(rf[i] | df[j])
            table.append((float(hits.mean()), float(np.median(fa_b)), rp, mp))
        out[name] = []
        for b in BUDGETS:
            t = pick(table, b)
            if t is None:
                out[name].append({"limit": b, "setting": None})
                continue
            test, hb[(name, b)] = evaluate(bs, rules_on, kind, t[2], t[3])
            out[name].append({"limit": b, "setting": {"rules": t[2], "detector": t[3]},
                              "tuning_caught": round(t[0], 3), "test": test})
        print("LEAD", name, [(p["limit"], p.get("test", {}).get("event_recall")) for p in out[name]], flush=True)
    rng = np.random.default_rng(0)
    diffs = {}
    for b in BUDGETS:
        for a, c in PAIRS:
            if (a, b) in hb and (c, b) in hb:
                d = []
                for _ in range(BOOT):
                    i = rng.integers(0, len(ev_b), len(ev_b))
                    d.append((hb[(a, b)][i].sum() - hb[(c, b)][i].sum()) / ev_b[i].sum())
                diffs[f"{a} minus {c} at {b:.2%}"] = [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]
    return {"tuning_buildings": len(tune_d), "test_buildings": len(test_d), "methods": out,
            "event_recall_difference_ci95": diffs}


# ---------------------------------------------------------------- injected faults
def flags_inj(data, rules_on, kind, rp, mp, which):
    out = []
    for d in data:
        f = mdq.rule_flags(d[f"y_{which}"], d["sd"], rp) if rules_on else np.zeros(len(d["y_clean"]), bool)
        if kind:
            f = f | det_flags(d, "model" if kind == "model" else "profile_abs", mp, which)
        out.append(f)
    return out


def per_meter_hits(data, ff, fc):
    """hits[m, type] and n[m, type] counting only new flags; false-alarm share per meter on the clean series."""
    H = np.zeros((len(data), len(mdq.FAULT_TYPES)))
    N = np.zeros_like(H)
    fa = np.zeros(len(data))
    for m, (d, f, c) in enumerate(zip(data, ff, fc)):
        new = f & ~c
        for e in d["events"]:
            k = mdq.FAULT_TYPES.index(e.kind)
            N[m, k] += 1
            H[m, k] += mdq.event_hit(new, e)
        fa[m] = c[~np.isnan(d["y_clean"])].mean()
    return H, N, fa


def injected_part():
    fz = json.load(open("results/frozen_params.json"))
    cl, _, _ = mdq.load()
    tune_d = pickle.load(open(f"data/prepared_seed1_{len(fz['tuning_meters'])}.pkl", "rb"))
    test_d = pickle.load(open(f"data/prepared_seed2_{len(fz['test_meters'])}.pkl", "rb"))
    add_scores(tune_d, cl)
    add_scores(test_d, cl)
    out, hn = {}, {}
    for name, (rules_on, kind) in METHODS.items():
        rg, dg = (RULE_GRID if rules_on else [None]), (DET_GRID if kind else [None])
        zero = [np.zeros(len(d["y_clean"]), bool) for d in tune_d]
        rf = [(flags_inj(tune_d, True, None, p, None, "fault"), flags_inj(tune_d, True, None, p, None, "clean"))
              if p else (zero, zero) for p in rg]
        df = [(flags_inj(tune_d, False, kind, None, p, "fault"), flags_inj(tune_d, False, kind, None, p, "clean"))
              if p else (zero, zero) for p in dg]
        table = []
        for (i, rp), (j, mp) in itertools.product(enumerate(rg), enumerate(dg)):
            ff = [a | b for a, b in zip(rf[i][0], df[j][0])]
            fc = [a | b for a, b in zip(rf[i][1], df[j][1])]
            H, N, fa = per_meter_hits(tune_d, ff, fc)
            table.append((float(np.mean(H.sum(0) / N.sum(0))), float(np.median(fa)), rp, mp))
        out[name] = []
        for b in BUDGETS:
            t = pick(table, b)
            if t is None:
                out[name].append({"limit": b, "setting": None})
                continue
            ff = flags_inj(test_d, rules_on, kind, t[2], t[3], "fault")
            fc = flags_inj(test_d, rules_on, kind, t[2], t[3], "clean")
            H, N, fa = per_meter_hits(test_d, ff, fc)
            hn[(name, b)] = (H, N)
            out[name].append({"limit": b, "setting": {"rules": t[2], "detector": t[3]}, "tuning_caught": round(t[0], 3),
                              "test": {"mean_recall": round(float(np.mean(H.sum(0) / N.sum(0))), 3),
                                       "recall_by_type": dict(zip(mdq.FAULT_TYPES, np.round(H.sum(0) / N.sum(0), 3).tolist())),
                                       "false_alarm_median_building": round(float(np.median(fa)), 4)}})
        print("injected", name, [(p["limit"], p.get("test", {}).get("mean_recall")) for p in out[name]], flush=True)
    rng = np.random.default_rng(0)
    diffs = {}
    n = len(test_d)
    for b in BUDGETS:
        for a, c in PAIRS:
            if (a, b) in hn and (c, b) in hn:
                (Ha, Na), (Hc, Nc) = hn[(a, b)], hn[(c, b)]
                d = []
                for _ in range(BOOT):
                    i = rng.integers(0, n, n)
                    d.append(np.mean(Ha[i].sum(0) / Na[i].sum(0)) - np.mean(Hc[i].sum(0) / Nc[i].sum(0)))
                diffs[f"{a} minus {c} at {b:.2%}"] = [round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])]
    return {"methods": out, "mean_recall_difference_ci95": diffs}


# ---------------------------------------------------------------- chart
STYLE = {"rules": ("#4C6A92", "-", "o", "Rules"), "model": ("#C0703A", "-", "s", "Model"),
         "profile": ("#C0703A", "--", "D", "Profile"), "rules+model": ("#5B8C5A", "-", "^", "Rules + model"),
         "rules+profile": ("#5B8C5A", "--", "v", "Rules + profile")}


def chart(res):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    panels = [(axes[0], res["injected"]["methods"], "mean_recall", "Injected faults, 200 test meters\n(mean share caught over 5 fault types, new flags only)"),
              (axes[1], res["lead"]["methods"], "event_recall", "Real labelled faults, LEAD1.0, 96 test buildings\n(share of labelled events caught)")]
    for ax, M, key, title in panels:
        for name, pts in M.items():
            pts = [p for p in pts if p.get("test")]
            pts = sorted(pts, key=lambda p: p["test"]["false_alarm_median_building"])
            x = [max(p["test"]["false_alarm_median_building"], 1e-4) * 100 for p in pts]  # 0 drawn at 0.01%
            y = [p["test"][key] for p in pts]
            c, ls, mk, lab = STYLE[name]
            ax.plot(x, y, ls, color=c, marker=mk, markersize=6, linewidth=2, label=lab,
                    markeredgecolor="white", markeredgewidth=1)
        ax.axvline(1, color="#c3c2b7", linewidth=1, zorder=0)
        ax.text(1.05, 0.03, "1% limit", color="#52514e", fontsize=8, transform=ax.get_xaxis_transform())
        ax.set_xscale("log")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("False alarms on the median test building (% of normal hours, log scale)", fontsize=8.5)
        ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Share of faults caught (test)", fontsize=9)
    axes[0].set_ylim(0, 1)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    plt.rcParams["svg.hashsalt"] = "equal_fa"
    fig.savefig("results/equal_fa.png", dpi=160)
    fig.savefig("results/equal_fa.svg", metadata={"Date": None})


def main():
    if os.environ.get("CHART_ONLY"):
        return chart(json.load(open("results/equal_fa.json")))
    res = {"note": __doc__.strip().splitlines()[0], "limits": BUDGETS,
           "lead": lead_part(), "injected": injected_part()}
    json.dump(res, open("results/equal_fa.json", "w"), indent=1)
    chart(res)


if __name__ == "__main__":
    main()
