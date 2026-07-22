"""Feature importance done the honest way: out-of-sample MDA (+ optional SHAP).

**MDA — Mean Decrease Accuracy** (López de Prado, AFML ch. 8). Train on the
training fold, measure OOS accuracy, then *permute one feature's column in the
test fold* and measure how much OOS accuracy drops. A feature that matters loses
accuracy when shuffled; a useless feature doesn't. Crucially this is measured
out-of-sample and is model-agnostic, so — unlike a tree's built-in "gain"
importance — it can't reward a feature just for being splittable on noise.

The whole thesis of this repo lives in this number: if the Fibonacci features
have real signal, they show positive MDA above the noise band; if they don't,
MDA says so plainly, and that null result is the honest finding.

SHAP is offered as an optional cross-check (``shap_values``) but never required.
"""
from __future__ import annotations

import numpy as np

from .model import Fold, make_classifier

__all__ = ["mda_importance", "shap_values"]


def mda_importance(X: np.ndarray, y: np.ndarray, folds: list[Fold],
                   feature_names: list[str], *, n_repeats: int = 5,
                   random_state: int = 0) -> list[dict]:
    """Out-of-sample permutation importance (MDA), averaged over folds/repeats.

    Returns a list of dicts sorted by mean importance descending:
    ``{"feature", "mda_mean", "mda_std"}``. ``mda_mean`` is the average OOS
    accuracy drop caused by shuffling that feature; ~0 (or negative) means "no
    evidence this feature helps".
    """
    rng = np.random.default_rng(random_state)
    n_feat = X.shape[1]
    per_feature = [[] for _ in range(n_feat)]
    for f in folds:
        clf = make_classifier(random_state)
        clf.fit(X[f.train], y[f.train])
        Xte = X[f.test]
        yte = y[f.test]
        base_acc = float((clf.predict(Xte) == yte).mean())
        for j in range(n_feat):
            drops = []
            for _ in range(n_repeats):
                Xp = Xte.copy()
                Xp[:, j] = rng.permutation(Xp[:, j])
                acc = float((clf.predict(Xp) == yte).mean())
                drops.append(base_acc - acc)
            per_feature[j].append(np.mean(drops))
    rows = []
    for j in range(n_feat):
        vals = np.asarray(per_feature[j], float)
        rows.append({"feature": feature_names[j],
                     "mda_mean": float(vals.mean()),
                     "mda_std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0})
    rows.sort(key=lambda d: -d["mda_mean"])
    return rows


def shap_values(X_train, y_train, X_explain, feature_names):   # pragma: no cover
    """Optional SHAP cross-check. Requires the ``shap`` package; returns mean
    |SHAP| per feature. Raises a clear error if shap isn't installed."""
    try:
        import shap
    except Exception as e:
        raise ImportError("shap_values needs `pip install shap`") from e
    clf = make_classifier()
    clf.fit(X_train, y_train)
    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(X_explain)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(-mean_abs)
    return [{"feature": feature_names[i], "mean_abs_shap": float(mean_abs[i])}
            for i in order]
