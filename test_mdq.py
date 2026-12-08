import numpy as np
import pandas as pd

import mdq

RP = dict(zero_min=1, stuck_min=6, spike_k=8)


def series(n=24 * 365, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return 50 + 20 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 2, n)


def test_inject_truth_matches_changes_and_events_do_not_overlap():
    y = series()
    yf, truth, events = mdq.inject(y, float(np.std(y)), np.random.default_rng(1))
    assert {e.kind for e in events} == set(mdq.FAULT_TYPES)
    changed = ~np.isclose(yf, y)
    assert not (changed & ~truth).any()          # nothing changed outside the truth mask
    spans = sorted((e.start, e.start + e.length) for e in events)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_rules_catch_zeros_stuck_spike_and_not_clean_noise():
    y = series()
    assert not mdq.rule_flags(y, float(np.std(y)), RP).any()
    sd = float(np.std(y))
    z = y.copy(); z[100:110] = 0
    assert mdq.rule_flags(z, sd, RP)[100:110].all()
    s = y.copy(); s[200:230] = s[199]
    assert mdq.rule_flags(s, sd, RP)[200:230].all()
    k = y.copy(); k[300] += 8 * sd
    assert mdq.rule_flags(k, sd, RP)[300]


def test_model_trained_on_first_year_only_flags_a_drift():
    idx = pd.date_range("2016-01-01", "2017-12-31 23:00", freq="h")
    rng = np.random.default_rng(3)
    temp = np.asarray(10 + 10 * np.sin(2 * np.pi * idx.day_of_year / 366) + rng.normal(0, 1, len(idx)))
    w = pd.DataFrame({"airTemperature": temp, "dewTemperature": temp - 5}, index=idx)
    y = np.asarray(50 + 20 * np.sin(2 * np.pi * idx.hour / 24) + 1.5 * temp + rng.normal(0, 2, len(idx)))
    X = mdq.calendar_features(idx, w)
    tr = idx.year == 2016
    model, scale = mdq.fit_model(y[tr], X[tr])
    y17 = y[~tr].copy()
    y17[2000:2300] *= 1.4
    z, zw = mdq.model_scores(y17, model.predict(X[~tr]), scale)
    f = mdq.model_flags(y17, z, zw, dict(k_point=8, k_window=3))
    assert f[2000:2300].mean() > 0.8
    assert f[:1500].mean() < 0.02


def test_event_hit_and_score_meter():
    n = 500
    ev = [mdq.Event("stuck", 100, 20), mdq.Event("spike", 300, 1)]
    truth = np.zeros(n, bool)
    truth[100:120] = True
    truth[300] = True
    flag = np.zeros(n, bool)
    flag[99] = True    # one hour before the stuck event: inside the +-1 h tolerance
    flag[400] = True   # a false alarm
    assert mdq.event_hit(flag, ev[0]) and not mdq.event_hit(flag, ev[1])
    r = mdq.score_meter(flag, truth, ev, np.zeros(n, bool), np.ones(n, bool))
    assert (r["stuck_hits"], r["spike_hits"], r["tp"], r["fp"]) == (1, 0, 0, 2)
    assert (r["stuck_hours"], r["stuck_hours_hit"], r["clean_flags"], r["clean_hours"]) == (20, 0, 0, n)


def test_injected_values_differ_inside_truth():
    rng = np.random.default_rng(5)
    y = 10 + np.sin(np.arange(24 * 365) * 2 * np.pi / 24) * 3 + rng.normal(0, 0.3, 24 * 365)
    yf, truth, events = mdq.inject(y, float(np.std(y)), rng)
    for e in events:
        if e.kind in ("spike", "zeros", "drift"):
            assert (yf[e.start:e.start + e.length] != y[e.start:e.start + e.length]).all(), e


def test_rules_survive_odd_meters():
    # found in the user test (TEST_SCENARIOS.md): none of these may crash
    p = dict(zero_min=3, stuck_min=6, spike_k=4)
    assert mdq.rule_flags(np.array([]), 1.0, p).size == 0
    assert not mdq.rule_flags(np.full(200, np.nan), 1.0, p).any()  # all missing: nothing to flag
    assert mdq.rule_flags(np.full(200, 7.0), 0.0, p).all()         # a constant meter is stuck
    assert mdq.rule_flags(np.zeros(200), 0.0, p).all()             # all zeros
    y = np.r_[np.full(100, 50.0), -np.ones(10), np.full(90, 50.0)]
    assert mdq.rule_flags(y, 10.0, p)[100:110].all()               # negative readings
