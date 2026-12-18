import numpy as np

import learned_detectors as L


def building(n=24 * 30, seed=0):
    rng = np.random.default_rng(seed)
    y = 50 + 20 * np.sin(2 * np.pi * np.arange(n) / 24) + rng.normal(0, 2, n)
    z = np.zeros(n)
    return {"y": y, "sd": float(np.std(y)), "z": z, "zw": z, "pz": z, "pzw": z,
            "lab": np.zeros(n, bool), "scored": np.ones(n, bool)}


def test_run_length():
    m = np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)
    assert L.run_length(m).tolist() == [0, 2, 2, 0, 3, 3, 3, 0]


def test_features_ignore_labels_and_mark_runs():
    b = building()
    b["y"][100:112] = 0.0            # a 12-hour zero run
    b["y"][300:306] = b["y"][299]    # 6 hours stuck at the previous value
    X1 = L.features(b)
    b2 = {**b, "lab": np.ones(len(b["y"]), bool)}
    assert np.array_equal(X1, L.features(b2), equal_nan=True)  # inputs never see the labels
    zr, sr = L.FEATURES.index("zero_run"), L.FEATURES.index("same_value_run")
    assert (X1[100:112, zr] == 12).all() and X1[99, zr] == 0
    assert (X1[299:306, sr] == 7).all()
    assert X1.shape == (len(b["y"]), len(L.FEATURES))


def test_missing_hours_are_blank_and_never_flagged():
    b = building()
    b["y"][50] = np.nan
    assert np.isnan(L.features(b)[50]).all()


def test_pick_respects_the_false_alarm_limit():
    table = [(0.9, 0.02, None, 0.1), (0.8, 0.009, None, 0.2), (0.8, 0.005, None, 0.3), (0.5, 0.001, None, 0.5)]
    assert L.pick(table, 0.01)[3] == 0.3   # most caught within 1%, then fewer false alarms
    assert L.pick(table, 0.0005) is None
