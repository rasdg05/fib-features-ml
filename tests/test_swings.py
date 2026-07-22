import numpy as np

from fibfeatures.swings import confirmed_pivot_series, find_pivots


def test_find_pivots_on_zigzag():
    # clean zigzag: peaks at odd multiples, troughs at even
    x = np.array([0, 2, 0, 3, 0, 4, 0, 5, 0], float)
    piv = find_pivots(x, x, strength=1)
    kinds = [p.kind for p in piv]
    assert "high" in kinds and "low" in kinds


def test_confirmed_pivots_are_causal():
    rng = np.random.default_rng(0)
    h = np.cumsum(rng.normal(0, 1, 300)) + 100
    l = h - np.abs(rng.normal(0, 0.5, 300))
    last_high, last_low = confirmed_pivot_series(h, l, strength=3)
    # a confirmed pivot index at bar t must be at least `strength` bars in the past
    for t in range(len(h)):
        if last_high[t] >= 0:
            assert last_high[t] <= t - 3
        if last_low[t] >= 0:
            assert last_low[t] <= t - 3


def test_confirmed_series_prefix_invariance():
    # appending future bars must not change already-confirmed pivots (no look-ahead)
    rng = np.random.default_rng(1)
    h = np.cumsum(rng.normal(0, 1, 400)) + 100
    l = h - np.abs(rng.normal(0, 0.5, 400))
    full_hi, full_lo = confirmed_pivot_series(h, l, strength=3)
    pre_hi, pre_lo = confirmed_pivot_series(h[:250], l[:250], strength=3)
    assert np.array_equal(full_hi[:250], pre_hi)
    assert np.array_equal(full_lo[:250], pre_lo)
