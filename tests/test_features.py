import numpy as np

from fibfeatures.data import synthetic_ohlc
from fibfeatures.features import (
    OTE_HIGH, OTE_LOW, extract_fib_features, fib_feature_names,
)


def test_feature_names_match_output():
    o = synthetic_ohlc(n=500, seed=0)
    F = extract_fib_features(o.open, o.high, o.low, o.close)
    assert set(F.keys()) == set(fib_feature_names())
    for v in F.values():
        assert len(v) == len(o.close)


def test_retracement_in_unit_interval_and_ote_consistent():
    o = synthetic_ohlc(n=2000, seed=2)
    F = extract_fib_features(o.open, o.high, o.low, o.close)
    r = F["fib_retracement"]
    finite = np.isfinite(r)
    assert (r[finite] >= 0.0).all() and (r[finite] <= 1.0).all()
    # in_ote flag must agree with the retracement value it is derived from
    ote = F["fib_in_ote"]
    both = finite & np.isfinite(ote)
    expected = ((r[both] >= OTE_LOW) & (r[both] <= OTE_HIGH)).astype(float)
    assert np.array_equal(ote[both], expected)


def test_pd_signed_is_retracement_minus_half():
    o = synthetic_ohlc(n=1000, seed=3)
    F = extract_fib_features(o.open, o.high, o.low, o.close)
    m = np.isfinite(F["fib_retracement"]) & np.isfinite(F["fib_pd_signed"])
    assert np.allclose(F["fib_pd_signed"][m], F["fib_retracement"][m] - 0.5)


def test_features_are_causal():
    # feature at bar t must not change when future bars are appended
    o = synthetic_ohlc(n=1500, seed=4)
    F_full = extract_fib_features(o.open, o.high, o.low, o.close)
    k = 900
    F_pre = extract_fib_features(o.open[:k], o.high[:k], o.low[:k], o.close[:k])
    for name in fib_feature_names():
        a, b = F_full[name][:k], F_pre[name]
        m = np.isfinite(a) & np.isfinite(b)
        assert np.allclose(a[m], b[m]), f"{name} leaked future info"
