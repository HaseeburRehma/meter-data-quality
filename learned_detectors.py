"""Detectors that learn from the real labels: a supervised classifier and an isolation forest (added 18 Dec 2026).

Every earlier method is a rule or a forecast with a threshold; none of them learns what an anomaly looks like.
LEAD1.0 labels every hour of 2016 for 198 usable buildings, so a model can learn from the labels of some buildings
and be tested on others. Earlier results don't change.

Methods:
- classifier: gradient-boosted trees (scikit-learn HistGradientBoostingClassifier) that give each hour a probability
  of being labelled anomalous. Inputs are scale-free and computed per building from its own readings (below),
  plus the earlier model and profile scores. Trained only on the tuning buildings' labels.
- classifier+rules: an hour is flagged if the classifier or the rules flag it.
- isolation_forest: unsupervised; one isolation forest per building on the same inputs, no labels used. Only the
  threshold is tuned on the labels.
- rules, rules+model: retuned here exactly as in lead_tune.py, as the comparison.

Fixed before the test buildings were scored:
- Split (main): lead_tune.split_by_building (half of each site's buildings, seed 7): 102 tuning, 96 test.
  Also the two whole-site groups of lead_tune.py, both directions.
- The classifier's threshold is chosen on out-of-fold probabilities: the tuning buildings are cut into 4 groups,
  each group is scored by a classifier trained on the other 3, so no building is scored by a model that saw its
  labels. The classifier used on the test buildings is then trained on all tuning buildings.
- Objective, as everywhere: the most labelled events caught on the tuning buildings, on the condition that the
  median tuning building has at most 1% of its normal hours flagged (ties: fewer false alarms). Also the ladder of
  limits of equal_fa.py (0.1% to 5%).
- Model settings were fixed by hand before any run (below) and not tuned.
- Several inputs look up to 12 hours ahead (centred windows, the next hour), so like the 24-hour model window this
  is an after-the-fact check of a day's data, not a real-time alarm.

Output: results/learned_detectors.json, results/learned_detectors.png, results/learned_detectors.svg
"""
import itertools
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.model_selection import GroupKFold

import mdq
from lead_score import prepare
from lead_tune import (BUDGET, DET_GRID, RULE_GRID, SITE_GROUPS, Block, boot_diff, evaluate, rule_fn,
                       split_by_building, tune)

BUDGETS = [0.001, 0.0025, 0.005, 0.01, 0.02, 0.05]  # as equal_fa.py
CLF = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=1.0,
           early_stopping=False, random_state=0)
FOLDS = 4
FEATURES = ["y_sd", "y_rel_week", "is_zero", "is_negative", "diff_prev_sd", "diff_next_sd", "spike_ratio",
            "same_value_run", "zero_run", "missing_24h", "std_24h_sd", "mean_24h_sd",
            "model_z", "model_z_24h", "profile_z", "profile_z_24h", "hour", "weekday"]


def run_length(mask):
    """For each hour, the length of the run of True values it belongs to (0 where False)."""
    out = np.zeros(len(mask), int)
    s, e = mdq._runs(mask)
    for a, b in zip(s, e):
        out[a:b] = b - a
    return out


def features(b, start="2016-01-01"):
    """Per-hour inputs for one building, scale-free so that one model can serve all buildings."""
    y, sd = b["y"], b["sd"]
    n = len(y)
    s = pd.Series(y)
    v = ~np.isnan(y)
    d_prev = np.r_[np.nan, np.diff(y)]
    d_next = np.r_[-np.diff(y), np.nan]
    # the rules' own spread: robust size of hour-to-hour changes over the surrounding week
    spread = (pd.Series(np.abs(d_prev)).rolling(169, center=True, min_periods=48).median().to_numpy() * 1.4826
              + 1e-3 * sd + 1e-9)
    same_dir = np.sign(d_prev) == np.sign(d_next)
    with np.errstate(invalid="ignore", divide="ignore"):
        spike = np.where(same_dir, np.minimum(np.abs(d_prev), np.abs(d_next)) / spread, 0.0)
        week_med = s.rolling(169, center=True, min_periods=48).median().to_numpy()
        rel = np.where(np.abs(week_med) > 1e-9, y / week_med, np.nan)
    same = np.zeros(n, bool)
    same[1:] = v[1:] & v[:-1] & (np.abs(np.diff(y)) <= 1e-3 * sd)
    same_run = run_length(same | np.r_[same[1:], False])
    hours = pd.date_range(start, periods=n, freq="h")
    X = np.column_stack([
        y / sd, rel, (y == 0).astype(float), (y < 0).astype(float), d_prev / sd, d_next / sd, spike,
        same_run, run_length(v & (y == 0)),
        pd.Series((~v).astype(float)).rolling(24, center=True, min_periods=1).sum().to_numpy(),
        s.rolling(24, center=True, min_periods=6).std().to_numpy() / sd,
        s.rolling(24, center=True, min_periods=6).mean().to_numpy() / sd,
        b["z"], b["zw"], b["pz"], b["pzw"], hours.hour, hours.day_of_week])
    X[~v] = np.nan  # an hour without a reading is never flagged; keep its row out of training too
    return X.astype(np.float32)


def train_rows(data, X):
    rows = [np.where(b["scored"] & ~np.isnan(b["y"]))[0] for b in data]
    Xt = np.concatenate([x[r] for x, r in zip(X, rows)])
    yt = np.concatenate([b["lab"][r] for b, r in zip(data, rows)])
    g = np.concatenate([[i] * len(r) for i, r in enumerate(rows)])
    return Xt, yt, g


def classifier_scores(tune_d, test_d, X_tune, X_test):
    """Out-of-fold probabilities on the tuning buildings, and probabilities from a model trained on all tuning
    buildings for the test buildings."""
    Xt, yt, g = train_rows(tune_d, X_tune)
    oof = [None] * len(tune_d)
    for k, (tr, _) in enumerate(GroupKFold(FOLDS).split(Xt, yt, g)):
        held = sorted(set(range(len(tune_d))) - set(np.unique(g[tr])))
        m = HistGradientBoostingClassifier(**CLF).fit(Xt[tr], yt[tr])
        for i in held:
            oof[i] = m.predict_proba(X_tune[i])[:, 1] * ~np.isnan(tune_d[i]["y"])
        print(f"  fold {k + 1}/{FOLDS} done", flush=True)
    m = HistGradientBoostingClassifier(**CLF).fit(Xt, yt)
    test = [m.predict_proba(x)[:, 1] * ~np.isnan(b["y"]) for x, b in zip(X_test, test_d)]
    return oof, test, m


def iforest_scores(data, X):
    out = []
    for b, x in zip(data, X):
        ok = ~np.isnan(b["y"])
        xi = np.nan_to_num(x[ok], nan=0.0, posinf=0.0, neginf=0.0)
        f = IsolationForest(n_estimators=100, max_samples=1024, random_state=0).fit(xi)
        sc = np.zeros(len(b["y"]))
        sc[ok] = -f.score_samples(xi)  # higher = more unusual
        out.append(sc)
    return out


THRESHOLDS = {"clf": np.r_[np.linspace(0.02, 0.2, 10), np.linspace(0.25, 0.95, 15)],
              "iforest": np.linspace(0.45, 0.80, 36)}


def table_for(block, score_key, rules_on, thresholds):
    """(events caught, median false alarms, rule setting, threshold) for every combination on one block."""
    zero = np.zeros(block.off[-1], bool)
    rf = [(block.flags(rule_fn(p)), p) for p in RULE_GRID] if rules_on else [(zero, None)]
    sc = np.concatenate([b[score_key] for b in block.data])
    out = []
    for t in thresholds:
        f = sc > t
        for r, p in rf:
            hits, fa_b = block.score(r | f)
            out.append((float(hits.mean()), float(np.median(fa_b)), p, float(t)))
    return out


def pick(table, budget):
    ok = [t for t in table if t[1] <= budget]
    return max(ok, key=lambda t: (t[0], -t[1])) if ok else None


def evaluate_score(block, score_key, rules, threshold):
    f = np.concatenate([b[score_key] for b in block.data]) > threshold
    if rules:
        f |= block.flags(rule_fn(rules))
    hits, fa_b = block.score(f)
    ch, _ = block.score(f, chance=True)
    fs = f & block.scored
    tp = (fs & block.lab).sum()
    prec, rec_h = tp / max(fs.sum(), 1), tp / block.lab.sum()
    hb = np.bincount(block.ev_b, weights=hits, minlength=len(block.data))
    return {"event_recall": round(float(hits.mean()), 3), "event_recall_by_chance": round(float(ch.mean()), 3),
            "hour_recall": round(float(rec_h), 3), "precision": round(float(prec), 3),
            "f1": round(float(2 * prec * rec_h / max(prec + rec_h, 1e-9)), 3),
            "false_alarm_median_building": round(float(np.median(fa_b)), 4),
            "buildings_over_1pct_false_alarms": int((fa_b > 0.01).sum())}, hb


def run_split(tune_d, test_d, X_by_meter, label, ladder=False):
    X_tune = [X_by_meter[b["meter"]] for b in tune_d]
    X_test = [X_by_meter[b["meter"]] for b in test_d]
    oof, ptest, model = classifier_scores(tune_d, test_d, X_tune, X_test)
    tune_d = [{**b, "clf": p} for b, p in zip(tune_d, oof)]
    test_d = [{**b, "clf": p} for b, p in zip(test_d, ptest)]
    bt, bs = Block(tune_d), Block(test_d)
    ev_b = np.bincount(bs.ev_b, minlength=len(test_d))
    res = {"tuning_buildings": len(tune_d), "test_buildings": len(test_d), "test_events": int(len(bs.s)),
           "methods": {}}
    hb = {}
    tables = {"classifier": table_for(bt, "clf", False, THRESHOLDS["clf"]),
              "classifier+rules": table_for(bt, "clf", True, THRESHOLDS["clf"]),
              "isolation_forest": table_for(bt, "iforest", False, THRESHOLDS["iforest"])}
    key = {"classifier": "clf", "classifier+rules": "clf", "isolation_forest": "iforest"}
    if ladder:  # rules alone at every limit, tuned the same way, so every limit gets a paired interval
        tables["rules_at_each_limit"] = table_for(bt, "clf", True, [np.inf])
        key["rules_at_each_limit"] = "clf"
    budgets = BUDGETS if ladder else [BUDGET]
    for name, table in tables.items():
        res["methods"][name] = []
        for bud in budgets:
            t = pick(table, bud)
            if t is None:
                res["methods"][name].append({"limit": bud, "setting": None})
                continue
            test, hb[(name, bud)] = evaluate_score(bs, key[name], t[2], t[3])
            res["methods"][name].append({"limit": bud, "setting": {"rules": t[2], "threshold": round(t[3], 3) if np.isfinite(t[3]) else None},
                                         "tuning_caught": round(t[0], 3),
                                         "tuning_false_alarm_median_building": round(t[1], 4), "test": test})
            print(label, name, bud, t[2], round(t[3], 3), test, flush=True)
    for name, rules_on, kind in [("rules", True, None), ("rules+model", True, "model")]:
        best = tune(bt, rules_on, kind)
        test, hb[(name, BUDGET)] = evaluate(bs, rules_on, kind, best[1], best[2])
        res["methods"][name] = [{"limit": BUDGET, "setting": {"rules": best[1], "detector": best[2]},
                                 "tuning_caught": round(float(best[0][0]), 3), "test": test}]
        print(label, name, test, flush=True)
    rng = np.random.default_rng(0)
    pairs = [("classifier", "rules"), ("classifier+rules", "rules"), ("classifier+rules", "rules+model"),
             ("classifier", "rules+model"), ("isolation_forest", "rules")]
    res["test_event_recall_difference_ci95_at_1pct"] = {
        f"{a} minus {b}": boot_diff(hb[(a, BUDGET)], hb[(b, BUDGET)], ev_b, rng)
        for a, b in pairs if (a, BUDGET) in hb and (b, BUDGET) in hb}
    if ladder:
        r = "rules_at_each_limit"
        res["test_event_recall_difference_ci95_by_limit"] = {
            f"{a} minus rules at {bud:.2%}": boot_diff(hb[(a, bud)], hb[(r, bud)], ev_b, rng)
            for bud in budgets for a in ("classifier", "classifier+rules", "isolation_forest")
            if (a, bud) in hb and (r, bud) in hb}
        # The 1% limit lets the classifier exceed the rules' false alarms on the test buildings. Here it may not:
        # the classifier at the highest limit whose test false alarms are no higher than the rules' at 1%.
        fa_rules = res["methods"]["rules"][0]["test"]["false_alarm_median_building"]
        ok = [p for p in res["methods"]["classifier"]
              if p.get("test") and p["test"]["false_alarm_median_building"] <= fa_rules]
        if ok:
            p = max(ok, key=lambda p: p["limit"])
            res["classifier_with_no_more_false_alarms_than_rules_at_1pct"] = {
                "classifier_limit": p["limit"], "classifier_false_alarms": p["test"]["false_alarm_median_building"],
                "rules_false_alarms": fa_rules, "classifier_event_recall": p["test"]["event_recall"],
                "rules_event_recall": res["methods"]["rules"][0]["test"]["event_recall"],
                "difference_ci95": boot_diff(hb[("classifier", p["limit"])], hb[("rules", BUDGET)], ev_b, rng)}
    return res, model


def importance(model, data, X, rng, n=200_000, reps=3):
    """Drop in average precision on the test buildings' scored hours when one input is shuffled."""
    from sklearn.metrics import average_precision_score
    Xt, yt, _ = train_rows(data, X)
    take = rng.choice(len(yt), min(n, len(yt)), replace=False)
    Xs, ys = Xt[take], yt[take]
    base = average_precision_score(ys, model.predict_proba(Xs)[:, 1])
    out = {}
    for j, f in enumerate(FEATURES):
        d = []
        for _ in range(reps):
            Xp = Xs.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            d.append(base - average_precision_score(ys, model.predict_proba(Xp)[:, 1]))
        out[f] = round(float(np.mean(d)), 4)
    return {"average_precision": round(float(base), 3),
            "drop_when_shuffled": dict(sorted(out.items(), key=lambda kv: -kv[1]))}


def chart(main, eq):
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    style = {"rules": ("#2a78d6", "o"), "rules+model": ("#eb6834", "s"), "classifier": ("#6250d6", "D"),
             "classifier+rules": ("#1f9e89", "^"), "isolation_forest": ("#898781", "v")}
    names = {"rules": "Rules", "rules+model": "Rules + model", "classifier": "Classifier (learned from labels)",
             "classifier+rules": "Classifier + rules", "isolation_forest": "Isolation forest"}
    for k in ["rules", "rules+model"]:
        src = main["rules_at_each_limit"] if k == "rules" else eq[k]
        pts = [(p["test"]["false_alarm_median_building"], p["test"]["event_recall"]) for p in src if p.get("test")]
        ax.plot(*zip(*pts), color=style[k][0], marker=style[k][1], ms=5, lw=2, label=names[k])
    for k in ["classifier", "classifier+rules", "isolation_forest"]:
        pts = [(p["test"]["false_alarm_median_building"], p["test"]["event_recall"]) for p in main[k] if p.get("test")]
        ax.plot(*zip(*pts), color=style[k][0], marker=style[k][1], ms=5, lw=2, label=names[k])
    ax.set_xscale("log")
    ax.set_xlabel("False alarms on the median test building (share of normal hours)")
    ax.set_ylabel("Share of labelled events caught")
    ax.set_title("Real labelled faults, LEAD1.0, 96 test buildings", fontsize=9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}"))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/learned_detectors.png", dpi=160)
    plt.rcParams["svg.hashsalt"] = "learned-detectors"
    fig.savefig("results/learned_detectors.svg", metadata={"Date": None})


def main():
    data, _ = prepare()
    X_by_meter = {b["meter"]: features(b) for b in data}
    print("isolation forests ...", flush=True)
    for b, s in zip(data, iforest_scores(data, [X_by_meter[b["meter"]] for b in data])):
        b["iforest"] = s
    out = {"note": __doc__.strip().splitlines()[0], "objective": "max event recall, median-building false alarms <= limit",
           "classifier_settings": {k: v for k, v in CLF.items()}, "features": FEATURES,
           "labelled_share_of_scored_hours": round(float(np.concatenate([b["lab"] for b in data]).sum()
                                                         / np.concatenate([b["scored"] for b in data]).sum()), 4)}
    tune_d, test_d = split_by_building(data)
    main_res, model = run_split(tune_d, test_d, X_by_meter, "buildings", ladder=True)
    out["split_by_building"] = main_res
    out["classifier_inputs_test_buildings"] = importance(model, test_d, [X_by_meter[b["meter"]] for b in test_d],
                                                         np.random.default_rng(0))
    groups = [[b for b in data if b["site"] in g] for g in SITE_GROUPS]
    out["split_by_site"] = {"tune_A_test_B": run_split(groups[0], groups[1], X_by_meter, "A->B")[0],
                            "tune_B_test_A": run_split(groups[1], groups[0], X_by_meter, "B->A")[0]}
    eq = json.load(open("results/equal_fa.json"))["lead"]["methods"]
    out["equal_fa_rules_from"] = "results/equal_fa.json (same split and tuning rule)"
    out["rules_ladder_matches_equal_fa"] = all(
        a["test"]["event_recall"] == b["test"]["event_recall"]
        for a, b in zip(main_res["methods"]["rules_at_each_limit"], eq["rules"]) if a.get("test") and b.get("test"))
    chart(main_res["methods"], eq)
    json.dump(out, open("results/learned_detectors.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "split_by_site"}, indent=1)[:4000])


if __name__ == "__main__":
    main()
