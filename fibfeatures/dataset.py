"""Assemble a modelling table: baseline features, fib features, and labels.

Returns aligned numpy arrays with the warm-up / unlabelled rows dropped, so the
model never sees a row with a NaN feature or a label that peeked past the end of
the series. Keeps the three column groups explicit so the experiment can train
on "baseline only" vs "baseline + fib" with the exact same rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .baseline_features import baseline_feature_names, extract_baseline_features
from .features import extract_fib_features, fib_feature_names
from .labeling import triple_barrier_labels

__all__ = ["Dataset", "build_dataset"]


@dataclass
class Dataset:
    X_base: np.ndarray            # (m, n_base)
    X_fib: np.ndarray             # (m, n_fib)
    y: np.ndarray                 # (m,) in {-1,0,1}
    rows: np.ndarray              # original bar index of each kept row
    base_names: list[str]
    fib_names: list[str]

    @property
    def X_all(self) -> np.ndarray:
        return np.hstack([X for X in (self.X_base, self.X_fib) if X.size])

    @property
    def all_names(self) -> list[str]:
        return self.base_names + self.fib_names


def build_dataset(ohlc, *, horizon: int = 24, mult: float = 1.5,
                  strength: int = 3, binary: bool = True) -> Dataset:
    """Build (X_base, X_fib, y). ``binary`` maps labels to {0,1} = {down/flat, up}
    for a cleaner classification target (kept consistent across feature sets)."""
    o, h, l, c = ohlc.open, ohlc.high, ohlc.low, ohlc.close
    base = extract_baseline_features(o, h, l, c)
    fib = extract_fib_features(o, h, l, c, strength=strength)
    y_raw = triple_barrier_labels(h, l, c, horizon=horizon, mult=mult)

    base_names = baseline_feature_names()
    fib_names = fib_feature_names()
    Xb = np.column_stack([base[k] for k in base_names])
    Xf = np.column_stack([fib[k] for k in fib_names])

    n = len(c)
    valid = np.ones(n, dtype=bool)
    valid &= np.isfinite(Xb).all(axis=1)
    valid &= np.isfinite(Xf).all(axis=1)
    valid[-horizon:] = False                      # no forward window for labels
    valid &= (np.arange(n) < n - horizon)

    rows = np.where(valid)[0]
    y = y_raw[rows]
    if binary:
        y = (y > 0).astype(int)
    return Dataset(X_base=Xb[rows], X_fib=Xf[rows], y=y, rows=rows,
                   base_names=base_names, fib_names=fib_names)
