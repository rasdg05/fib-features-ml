"""fib-features-ml: does Fibonacci / market-structure feature engineering carry
measurable, out-of-sample predictive power beyond a plain price/vol/RSI baseline?

The pipeline extracts causal Fibonacci features (retracement position, OTE,
confluence, leg symmetry, CHoCH, displacement) and plain baseline features from
OHLC, labels bars with the triple-barrier method, and answers the question with
purged walk-forward AUC and out-of-sample Mean-Decrease-Accuracy importance.
"""
from .features import extract_fib_features, fib_feature_names
from .baseline_features import extract_baseline_features, baseline_feature_names
from .labeling import triple_barrier_labels
from .dataset import build_dataset, Dataset
from .experiment import run_experiment

__version__ = "0.1.0"

__all__ = [
    "extract_fib_features", "fib_feature_names",
    "extract_baseline_features", "baseline_feature_names",
    "triple_barrier_labels",
    "build_dataset", "Dataset",
    "run_experiment",
]
