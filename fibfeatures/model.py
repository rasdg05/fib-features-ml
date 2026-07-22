"""Model + leakage-safe cross-validation.

The classifier is gradient-boosted trees — LightGBM if installed (the advisor's
suggestion and the usual first choice for tabular finance), otherwise
scikit-learn's ``HistGradientBoostingClassifier``, which is the same algorithm
family and ships without an extra dependency. The rest of the code is
model-agnostic, so swapping is one line.

The CV is **purged walk-forward**. Two properties matter for not fooling
yourself with overlapping triple-barrier labels:

* train is always strictly before test (walk-forward), and
* an ``embargo`` gap (>= the label horizon) sits between them, so a training
  bar's forward label window cannot overlap the test period.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["make_classifier", "purged_walk_forward", "cross_val_scores"]


def make_classifier(random_state: int = 0):
    """LightGBM if available, else sklearn HistGradientBoosting (same family)."""
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=300, learning_rate=0.03,
                              num_leaves=31, subsample=0.8, colsample_bytree=0.8,
                              random_state=random_state, verbose=-1)
    except Exception:
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_depth=4,
            l2_regularization=1.0, random_state=random_state)


@dataclass
class Fold:
    train: np.ndarray
    test: np.ndarray


def purged_walk_forward(n: int, n_splits: int = 5, embargo: int = 24,
                        min_train: int = 500) -> list[Fold]:
    """Expanding-window walk-forward with an embargo gap before each test block."""
    if n < min_train + 2:
        return []
    blocks = np.array_split(np.arange(n), n_splits + 1)[1:]
    folds = []
    for block in blocks:
        if len(block) == 0:
            continue
        train_end = int(block[0]) - embargo
        if train_end < min_train:
            continue
        folds.append(Fold(np.arange(0, train_end), np.asarray(block)))
    return folds


def _auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """ROC-AUC via rank statistic (no sklearn dependency needed here)."""
    y_true = np.asarray(y_true).astype(int)
    pos = score[y_true == 1]
    neg = score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), float)
    ranks[order] = np.arange(1, len(score) + 1)
    auc = (ranks[y_true == 1].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))
    return float(auc)


def cross_val_scores(X: np.ndarray, y: np.ndarray, folds: list[Fold],
                     random_state: int = 0) -> dict:
    """Train per fold, score OOS. Returns pooled accuracy, AUC, and per-fold AUC."""
    accs, aucs, all_true, all_score = [], [], [], []
    for f in folds:
        clf = make_classifier(random_state)
        clf.fit(X[f.train], y[f.train])
        if hasattr(clf, "predict_proba"):
            p = clf.predict_proba(X[f.test])[:, 1]
        else:                                   # pragma: no cover
            p = clf.decision_function(X[f.test])
        pred = (p >= 0.5).astype(int)
        accs.append(float((pred == y[f.test]).mean()))
        aucs.append(_auc(y[f.test], p))
        all_true.append(y[f.test])
        all_score.append(p)
    yt = np.concatenate(all_true)
    ys = np.concatenate(all_score)
    return {
        "accuracy": float(np.mean(accs)),
        "auc_pooled": _auc(yt, ys),
        "auc_folds": [round(a, 4) for a in aucs],
        "base_rate": float(yt.mean()),
        "n_test": int(len(yt)),
    }
