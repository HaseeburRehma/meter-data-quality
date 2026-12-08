"""Score the frozen methods on REAL, hand-labelled anomalies: LEAD1.0 (added 8 Dec 2026).

LEAD1.0 (Gulati & Arjunan, 2022; github.com/samy101/lead-dataset, file data/lead1.0-small.zip) labels every hour of
2016 for 200 ASHRAE GEPIII buildings as anomalous or not. All 200 are BDG2 meters (metadata.building_id_kaggle).

Choices, fixed before scoring:
- Settings: the frozen ones from results/frozen_params.json (rules, model, rules + model); the profile and
  rules + profile settings chosen on the tuning meters in extension.py. Nothing is tuned on LEAD.
- Year: LEAD labels 2016, the year the frozen model was trained on. To keep training and scoring years apart,
  the model and the profile are fitted on 2017 (BDG2 cleaned file, as in run.py) and predict 2016.
- Readings: BDG2's raw 2016 file. LEAD's own reading column equals BDG2 raw except that zeros were blanked,
  and in 7,217 labelled zero hours the reading column holds 1.0 (the label value) instead of 0.
- Scored hours: only hours where LEAD shows a reading, i.e. hours its annotators saw. 2016 hours LEAD left
  blank are still part of the series the detectors run on, but are not scored.
- Buildings: those with site weather and at least 50% of 2017 hours present (needed to fit the model).
- Events: runs of consecutive labelled hours; caught if a flag falls within 1 hour of the run (as in mdq.event_hit).
  Chance level: the same flags moved by one week (168 h) and scored again.

Input:  data/lead/lead1.0-small.csv, BDG2 files.  Output: results/lead_scores.json, results/lead_per_building.csv
"""
import json
import os
import pickle

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

import mdq
from extension import profile_scores, windows

BOOT = 2000
METHODS = ["rules", "model", "profile", "rules+model", "rules+profile"]


def run_types(y, s, e):
    seg = y[s:e]
    if np.nanmax(np.abs(seg)) == 0:
        return "zeros"
    if e - s == 1:
        return "single hour"
    if e - s >= 3 and np.nanmax(seg) - np.nanmin(seg) <= 1e-6 * max(abs(np.nanmax(seg)), 1):
        return "stuck"
    return "other"


def prepare(cache="data/lead/prepared.pkl"):
    """Per building: 2016 readings, labels, scored hours, label runs, and the model / profile scores
    (fitted on 2017). Cached, because fitting takes a few minutes."""
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    if not os.path.exists("data/lead/lead1.0-small.csv"):
        raise SystemExit("data/lead/lead1.0-small.csv not found: download and unzip LEAD1.0 first (README, How to run).")
    lead = pd.read_csv("data/lead/lead1.0-small.csv", parse_dates=["timestamp"])
    cl, site_of, w = mdq.load()
    raw = pd.read_csv("data/electricity_raw.csv", index_col=0, parse_dates=True)
    meta = pd.read_csv("data/metadata.csv").dropna(subset=["building_id_kaggle"])
    k2b = dict(zip(meta.building_id_kaggle.astype(int), meta.building_id))
    idx16, idx17 = raw.loc["2016"].index, cl.loc["2017"].index
    sites = set(w.site_id.unique())
    test_meters, tune_meters = set(json.load(open("results/frozen_params.json"))["test_meters"]), \
        set(json.load(open("results/frozen_params.json"))["tuning_meters"])

    out, skipped = [], []
    for kid, g in lead.groupby("building_id"):
        m = k2b[kid]
        y17c = cl.loc[idx17, m].to_numpy(float)
        if site_of.get(m) not in sites or np.isnan(y17c).mean() > 0.5:
            skipped.append(m)
            continue
        g = g.set_index("timestamp").reindex(idx16)
        label = (g.anomaly == 1).to_numpy()
        scored = g.meter_reading.notna().to_numpy().copy()
        y = raw.loc[idx16, m].to_numpy(float)
        scored &= ~np.isnan(y)
        sd = float(np.nanstd(y17c))
        wx = mdq.site_weather(w, site_of[m], cl.index)
        X = mdq.calendar_features(cl.index, wx)
        model, scale = mdq.fit_model(y17c, X.loc[idx17], seed=0)
        z, zw = mdq.model_scores(y, model.predict(X.loc[idx16]), scale)
        pz = profile_scores(y17c, idx17, idx16, [y])[0]
        pzw, pza = windows(pz)  # signed window for profile, |z| window for rules + profile (as tuned)
        lab = label & scored
        d = np.diff(np.r_[0, lab.astype(int), 0])
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        evs = [(s, e, run_types(y, s, e)) for s, e in zip(starts, ends)]
        out.append(dict(meter=m, kaggle_id=int(kid), site=site_of[m],
                        set="test" if m in test_meters else ("tuning" if m in tune_meters else "other"),
                        y=y, sd=sd, z=z, zw=zw, pz=pz, pzw=pzw, pza=pza, lab=lab, scored=scored, evs=evs))
        print("prepared", m, flush=True)
    res = (out, skipped)
    pickle.dump(res, open(cache, "wb"))
    return res


def main():
    fz = json.load(open("results/frozen_params.json"))["params"]
    ext = json.load(open("results/extension.json"))["methods"]
    P = {"rules": (fz["rules"]["rules"], None), "model": (None, fz["model"]["model"]),
         "rules+model": (fz["hybrid"]["rules"], fz["hybrid"]["model"]),
         "profile": (None, ext["profile"]["detector"]), "rules+profile": (ext["rules+profile_abs_window"]["rules"],
                                                                         ext["rules+profile_abs_window"]["detector"])}
    data, skipped = prepare()
    rows, events_all = [], []
    for b in data:
        m, y, sd, z, zw, pz, pzw, pza = b["meter"], b["y"], b["sd"], b["z"], b["zw"], b["pz"], b["pzw"], b["pza"]
        lab, scored, evs = b["lab"], b["scored"], b["evs"]
        flags = {}
        for name, (rp, mp) in P.items():
            f = mdq.rule_flags(y, sd, rp) if rp else np.zeros(len(y), bool)
            if mp and "model" in name:
                f = f | mdq.model_flags(y, z, zw, mp)
            if mp and "profile" in name:
                f = f | mdq.model_flags(y, pz, pza if name == "rules+profile" else pzw, mp)
            flags[name] = f
        row = {"meter": m, "kaggle_id": b["kaggle_id"], "set": b["set"],
               "scored_hours": int(scored.sum()), "labelled_hours": int(lab.sum()), "events": len(evs)}
        for name, f in flags.items():
            fs = f & scored
            row[f"{name}_tp"] = int((fs & lab).sum())
            row[f"{name}_flags"] = int(fs.sum())
            row[f"{name}_fa"] = float((fs & ~lab).sum() / max((scored & ~lab).sum(), 1))
            row[f"{name}_hits"] = sum(bool(f[max(0, s - 1):e + 1].any()) for s, e, _ in evs)
            fr = np.roll(f, 168)  # chance level: the same flags moved by one week
            row[f"{name}_hits_chance"] = sum(bool(fr[max(0, s - 1):e + 1].any()) for s, e, _ in evs)
            for s, e, t in evs:
                events_all.append({"meter": m, "type": t, "length": int(e - s), "method": name,
                                   "hit": bool(f[max(0, s - 1):e + 1].any())})
        rows.append(row)
        print(m, row["events"], {k: row[f"{k}_hits"] for k in METHODS}, flush=True)

    R = pd.DataFrame(rows)
    E = pd.DataFrame(events_all)
    R.to_csv("results/lead_per_building.csv", index=False)

    def summary(R, E):
        out = {"buildings": int(len(R)), "scored_hours": int(R.scored_hours.sum()),
               "labelled_hours": int(R.labelled_hours.sum()), "events": int(R.events.sum())}
        for name in METHODS:
            tp, fl = R[f"{name}_tp"].sum(), R[f"{name}_flags"].sum()
            rec_h, prec = tp / R.labelled_hours.sum(), tp / max(fl, 1)
            out[name] = {"event_recall": round(float(R[f"{name}_hits"].sum() / R.events.sum()), 3),
                         "event_recall_by_chance": round(float(R[f"{name}_hits_chance"].sum() / R.events.sum()), 3),
                         "hour_recall": round(float(rec_h), 3), "precision": round(float(prec), 3),
                         "f1": round(float(2 * prec * rec_h / max(prec + rec_h, 1e-9)), 3),
                         "false_alarm_median_building": round(float(R[f"{name}_fa"].median()), 4),
                         "buildings_over_1pct_false_alarms": int((R[f"{name}_fa"] > 0.01).sum())}
            sub = E[E.method == name]
            out[name]["event_recall_by_type"] = {t: round(float(v), 3) for t, v in sub.groupby("type").hit.mean().items()}
        out["events_by_type"] = {t: int(v) for t, v in E[E.method == "rules"].type.value_counts().items()}
        return out

    res = {"note": __doc__.strip().splitlines()[0], "skipped_buildings": len(skipped), "all": summary(R, E)}
    # paired building bootstrap of event recall differences
    rng = np.random.default_rng(0)
    pairs = [("rules+model", "rules"), ("rules+model", "model"), ("model", "rules"), ("profile", "model"),
             ("rules+profile", "rules+model")]
    n = len(R)
    diffs = {f"{a} minus {b}": [] for a, b in pairs}
    for _ in range(BOOT):
        S = R.iloc[rng.integers(0, n, n)]
        ev = S.events.sum()
        for a, b in pairs:
            diffs[f"{a} minus {b}"].append((S[f"{a}_hits"].sum() - S[f"{b}_hits"].sum()) / ev)
    res["event_recall_difference_ci95"] = {k: [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]
                                           for k, v in diffs.items()}
    T = R[R.set == "test"]
    if len(T):
        res["our_test_meters_only"] = summary(T, E[E.meter.isin(T.meter)])
    json.dump(res, open("results/lead_scores.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
