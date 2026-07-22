"""The experiment: do Fibonacci features add out-of-sample predictive power?

Two questions, one honest answer each:

1. **Incremental value.** Train the same model on (a) baseline features only and
   (b) baseline + fib features, on the *same* purged walk-forward folds. Compare
   pooled OOS AUC. If (b) doesn't beat (a) by more than noise, the fib features
   add nothing.
2. **Which features carry it.** Run OOS MDA on the full baseline+fib set and see
   where the fib features land in the ranking — above the noise band, or buried.

This module just orchestrates; every number it returns comes from the leakage-
safe machinery in ``model`` and ``importance``.
"""
from __future__ import annotations

from .dataset import Dataset
from .importance import mda_importance
from .model import cross_val_scores, purged_walk_forward

__all__ = ["run_experiment"]


def run_experiment(ds: Dataset, *, n_splits: int = 5, embargo: int = 24,
                   min_train: int = 1000, n_repeats: int = 5,
                   random_state: int = 0) -> dict:
    n = len(ds.y)
    folds = purged_walk_forward(n, n_splits=n_splits, embargo=embargo,
                                min_train=min_train)
    if not folds:
        raise ValueError("not enough rows for the requested CV config")

    base = cross_val_scores(ds.X_base, ds.y, folds, random_state)
    allf = cross_val_scores(ds.X_all, ds.y, folds, random_state)

    mda = mda_importance(ds.X_all, ds.y, folds, ds.all_names,
                         n_repeats=n_repeats, random_state=random_state)
    fib_set = set(ds.fib_names)
    for row in mda:
        row["group"] = "fib" if row["feature"] in fib_set else "baseline"

    # how much of the top-k importance is fib?
    top = mda[:10]
    fib_in_top = sum(1 for r in top if r["group"] == "fib")

    return {
        "n_rows": n,
        "base_rate": base["base_rate"],
        "auc_baseline": base["auc_pooled"],
        "auc_baseline_plus_fib": allf["auc_pooled"],
        "auc_uplift": (allf["auc_pooled"] - base["auc_pooled"])
        if (allf["auc_pooled"] == allf["auc_pooled"]) else None,
        "acc_baseline": base["accuracy"],
        "acc_baseline_plus_fib": allf["accuracy"],
        "n_folds": len(folds),
        "mda": mda,
        "fib_in_top10": fib_in_top,
    }
