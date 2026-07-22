import numpy as np

from fibfeatures.data import synthetic_ohlc
from fibfeatures.dataset import build_dataset
from fibfeatures.labeling import triple_barrier_labels
from fibfeatures.model import purged_walk_forward
from fibfeatures.experiment import run_experiment


def test_labels_in_valid_set_and_tail_unlabelled():
    o = synthetic_ohlc(n=1000, seed=0)
    y = triple_barrier_labels(o.high, o.low, o.close, horizon=24, mult=1.5)
    assert set(np.unique(y)).issubset({-1, 0, 1})
    assert (y[-24:] == 0).all()          # no forward window -> label 0


def test_upper_barrier_gives_positive_label():
    # a strictly rising series must hit the upper barrier -> +1
    close = np.linspace(100, 130, 200)
    high = close + 0.1
    low = close - 0.1
    y = triple_barrier_labels(high, low, close, horizon=20, mult=1.0)
    assert (y[30:150] == 1).all()


def test_purged_walk_forward_has_embargo_gap():
    folds = purged_walk_forward(5000, n_splits=5, embargo=24, min_train=500)
    assert folds
    for f in folds:
        assert f.train.max() < f.test.min() - 24 + 1


def test_dataset_has_no_nan_and_groups_align():
    o = synthetic_ohlc(n=3000, seed=1)
    ds = build_dataset(o, horizon=24, mult=1.5)
    assert np.isfinite(ds.X_base).all() and np.isfinite(ds.X_fib).all()
    assert ds.X_all.shape[1] == len(ds.all_names)
    assert len(ds.y) == ds.X_base.shape[0] == ds.X_fib.shape[0]


def test_experiment_recovers_planted_fib_edge():
    """The headline sanity check: when a real OTE-dependent edge is planted into
    the data, the pipeline's out-of-sample AUC rises clearly above the no-edge
    (pure random walk, AUC ~0.5) case, and fib features appear in the importance
    ranking. This proves the pipeline can *see* an OTE-conditioned edge when it
    exists — so a null result on real data is a finding, not a bug."""
    def run(edge):
        o = synthetic_ohlc(n=8000, seed=1, ote_edge=edge)
        ds = build_dataset(o, horizon=24, mult=1.5)
        return run_experiment(ds, n_splits=5, embargo=24, min_train=1500, n_repeats=3)

    none = run(0.0)
    strong = run(0.006)
    # a pure random walk is unpredictable (~0.5); the planted OTE edge is not.
    assert none["auc_baseline_plus_fib"] < 0.55
    assert strong["auc_baseline_plus_fib"] > none["auc_baseline_plus_fib"] + 0.03
    # and at least one Fibonacci feature earns positive importance under the edge
    assert strong["fib_in_top10"] >= 1
