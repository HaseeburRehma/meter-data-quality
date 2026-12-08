"""Meter-data quality: hand-written rules vs a learned model vs both.

Data: Building Data Genome 2 (BDG2), hourly electricity meters, 2016-2017.
Faults are injected into 2017 so the truth is known; models learn from 2016 only.
"""
import os
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

FAULT_TYPES = ["spike", "stuck", "zeros", "drift", "shift"]
TRAIN_YEAR, TEST_YEAR = "2016", "2017"
# Every script imports this module; its data/ and results/ paths are relative to the project folder,
# so the scripts work from any folder.
os.chdir(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- data
def load(data_dir="data"):
    for f in ["electricity_cleaned.csv", "metadata.csv", "weather.csv"]:
        if not os.path.exists(f"{data_dir}/{f}"):
            raise SystemExit(f"{data_dir}/{f} not found: download the BDG2 files first (README, How to run).")
    cl = pd.read_csv(f"{data_dir}/electricity_cleaned.csv", index_col=0, parse_dates=True)
    meta = pd.read_csv(f"{data_dir}/metadata.csv", usecols=["building_id", "site_id"])
    w = pd.read_csv(f"{data_dir}/weather.csv", parse_dates=["timestamp"])
    w = w[["timestamp", "site_id", "airTemperature", "dewTemperature"]]
    return cl, meta.set_index("building_id")["site_id"], w


def load_prepared(seed, n):
    """The prepared meters cached by `run.py tune` (seed 1) and `run.py test` (seed 2)."""
    path = f"data/prepared_seed{seed}_{n}.pkl"
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: run `run.py tune` and `run.py test` first (README, How to run).")
    return pickle.load(open(path, "rb"))


def site_weather(w, site, index):
    s = w[w.site_id == site].set_index("timestamp")[["airTemperature", "dewTemperature"]]
    s = s[~s.index.duplicated()].reindex(index)
    return s.interpolate(limit=6).ffill().bfill()


def select_meters(cl, site_of, w, min_coverage=0.95, seed=42, n_tune=60, n_test=200, max_flat_share=0.10):
    """Meters with >=95% data in both years, weather for their site, and real variation."""
    sites_with_weather = set(w.site_id.unique())
    ok, flat = [], []
    for m in cl.columns:
        y16, y17 = cl.loc[TRAIN_YEAR, m], cl.loc[TEST_YEAR, m]
        if y16.notna().mean() < min_coverage or y17.notna().mean() < min_coverage:
            continue
        if site_of.get(m) not in sites_with_weather or y16.std() == 0:
            continue
        # screen out near-dead meters, judged on the training year only:
        # more than 10% of 2016 hours unchanged from the hour before
        v = y16.to_numpy(float)
        if np.nanmean(np.abs(np.diff(v)) <= 1e-3 * np.nanstd(v)) > max_flat_share:
            flat.append(m)
            continue
        ok.append(m)
    select_meters.flat_excluded = flat
    rng = np.random.default_rng(seed)
    ok = list(rng.permutation(sorted(ok)))
    return ok[:n_tune], ok[n_tune:n_tune + n_test], len(ok)


# ---------------------------------------------------------------- fault injection
@dataclass
class Event:
    kind: str
    start: int
    length: int


def inject(y, sd, rng, per_type=2, gap=48):
    """Return (faulty copy of y, truth mask, events). y is a float array with NaN for missing."""
    y = y.copy()
    n = len(y)
    truth = np.zeros(n, bool)
    busy = np.zeros(n, bool)
    events = []
    lengths = {"spike": (1, 1), "stuck": (12, 72), "zeros": (6, 48),
               "drift": (168, 504), "shift": (72, 168)}
    for kind in FAULT_TYPES:
        for _ in range(per_type):
            for _attempt in range(200):
                L = int(rng.integers(lengths[kind][0], lengths[kind][1] + 1))
                s = int(rng.integers(170, n - L - 1))  # leave room for shift look-back
                lo, hi = max(0, s - gap), min(n, s + L + gap)
                win = y[s:s + L]
                if busy[lo:hi].any() or np.isnan(win).mean() > 0.1 or np.isnan(y[s - 1]):
                    continue
                if kind == "spike":
                    y[s] = y[s] + rng.uniform(4, 8) * sd
                elif kind == "stuck":
                    y[s:s + L] = y[s - 1]
                elif kind == "zeros":
                    y[s:s + L] = 0.0
                elif kind == "drift":
                    f = rng.uniform(1.3, 1.6) if rng.random() < 0.5 else rng.uniform(0.55, 0.75)
                    y[s:s + L] = y[s:s + L] * f
                elif kind == "shift":
                    h = int(rng.integers(3, 7))
                    y[s:s + L] = y[s - h:s + L - h]
                truth[s:s + L] = True
                busy[lo:hi] = True
                events.append(Event(kind, s, L))
                break
    truth &= ~np.isnan(y)
    return y, truth, events


# ---------------------------------------------------------------- detectors
def _runs(mask):
    """Start/end (exclusive) of True runs."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return np.where(d == 1)[0], np.where(d == -1)[0]


def rule_flags(y, sd, p):
    """Hand-written rules. p: dict with zero_min, stuck_min, spike_k."""
    r = rule_reasons(y, sd, p)
    return r["negative"] | r["zero_run"] | r["stuck"] | r["spike"]


def rule_reasons(y, sd, p):
    """The same rules, one mask per rule, so a flag can say which check fired."""
    n = len(y)
    v = ~np.isnan(y)
    out = {}
    # negative readings
    out["negative"] = v & (y < 0)
    # zero runs
    flag = np.zeros(n, bool)
    for s, e in zip(*_runs(v & (y == 0))):
        if e - s >= p["zero_min"]:
            flag[s:e] = True
    out["zero_run"] = flag
    flag = np.zeros(n, bool)
    # stuck values: unchanged (within 0.1% of the meter's sd) for stuck_min hours, value > 0
    same = np.zeros(n, bool)
    same[1:] = v[1:] & v[:-1] & (np.abs(np.diff(y)) <= 1e-3 * sd) & (y[1:] > 0)
    for s, e in zip(*_runs(same)):
        if e - s + 1 >= p["stuck_min"]:
            flag[max(0, s - 1):e] = True
    out["stuck"] = flag
    # spikes: a jump away from both neighbours (same direction), each jump larger than
    # spike_k times the robust spread of hour-to-hour changes over the surrounding week
    d = np.full(n, np.nan)
    d[1:] = np.diff(y)
    spread = (pd.Series(np.abs(d)).rolling(169, center=True, min_periods=48).median()
              .to_numpy() * 1.4826 + 1e-3 * sd + 1e-9)
    up, down = d, np.r_[-d[1:], np.nan]          # y[t]-y[t-1], y[t]-y[t+1]
    with np.errstate(invalid="ignore"):
        jump = (np.sign(up) == np.sign(down)) & (np.minimum(np.abs(up), np.abs(down)) > p["spike_k"] * spread)
    out["spike"] = jump & v
    return out


def calendar_features(index, weather):
    X = pd.DataFrame(index=index)
    X["hour"] = index.hour
    X["dow"] = index.day_of_week
    doy = index.day_of_year
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * doy / 366), np.cos(2 * np.pi * doy / 366)
    X["temp"] = weather["airTemperature"].to_numpy()
    X["dew"] = weather["dewTemperature"].to_numpy()
    return X


def fit_model(y_train, X_train, seed=0):
    """Weather + calendar model fitted on the training year only.
    Residual spread comes from out-of-fold predictions (4 blocks of 3 months)."""
    ok = ~np.isnan(y_train)
    Xo, yo = X_train[ok], y_train[ok]
    month = Xo.index.month.to_numpy()
    oof = np.full(len(yo), np.nan)
    for b in range(4):
        test = (month - 1) // 3 == b
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=seed)
        m.fit(Xo[~test], yo[~test])
        oof[test] = m.predict(Xo[test])
    r = yo - oof
    scale = 1.4826 * np.median(np.abs(r - np.median(r)))
    model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=seed)
    model.fit(Xo, yo)
    return model, max(scale, 1e-9)


def model_scores(y, pred, scale):
    """Point z-score and 24 h rolling mean z-score of the residual."""
    z = (y - pred) / scale
    zw = pd.Series(z).rolling(24, center=True, min_periods=12).mean().to_numpy()
    return z, zw


def model_flags(y, z, zw, p):
    v = ~np.isnan(y)
    return v & ((np.abs(z) > p["k_point"]) | (np.abs(np.nan_to_num(zw)) > p["k_window"]))


# ---------------------------------------------------------------- scoring
def event_hit(flag, ev, tol=1):
    lo, hi = max(0, ev.start - tol), ev.start + ev.length + tol
    return bool(flag[lo:hi].any())


def score_meter(flag, truth, events, flag_clean, valid_clean):
    out = {"fp": int((flag & ~truth).sum()), "tp": int((flag & truth).sum()),
           "fault_h": int(truth.sum()),
           "clean_flags": int(flag_clean.sum()), "clean_hours": int(valid_clean.sum())}
    for k in FAULT_TYPES:
        evs = [e for e in events if e.kind == k]
        out[f"{k}_events"] = len(evs)
        out[f"{k}_hits"] = sum(event_hit(flag, e) for e in evs)
        hrs = np.zeros(len(flag), bool)
        for e in evs:
            hrs[e.start:e.start + e.length] = True
        hrs &= truth
        out[f"{k}_hours"] = int(hrs.sum())
        out[f"{k}_hours_hit"] = int((flag & hrs).sum())
    return out


def expected_from_prepared(d):
    """The model's expected value and residual scale for a prepared meter, recovered exactly from the cache:
    z = (y - expected) / scale on both the clean and the faulty series, so the hours an injection changed give
    scale = (y_fault - y_clean) / (z_fault - z_clean), and then expected = y_clean - z_clean * scale."""
    dz = d["z_fault"] - d["z_clean"]
    ok = ~np.isnan(dz) & (np.abs(dz) > 1e-6)
    scale = float(np.median((d["y_fault"][ok] - d["y_clean"][ok]) / dz[ok]))
    pred = d["y_clean"] - d["z_clean"] * scale
    gap = np.isnan(pred) & ~np.isnan(d["y_fault"])  # hours missing in the clean series but present after injection
    pred[gap] = (d["y_fault"] - d["z_fault"] * scale)[gap]
    return pred, scale
