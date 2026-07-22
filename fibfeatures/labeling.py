"""Labels: the triple-barrier method (López de Prado, AFML ch. 3).

For each bar we open a hypothetical position and see which of three barriers is
hit first over the next ``horizon`` bars:

* upper barrier (+ ``mult`` * ATR)  -> label +1
* lower barrier (- ``mult`` * ATR)  -> label -1
* vertical barrier (time runs out)  -> label = sign of the net return (or 0)

This is a far more honest target than "next-bar up/down": it respects a
realistic profit target / stop distance and a holding horizon, so a model that
learns it is learning something tradeable rather than microstructure noise.

We return integer labels in {-1, 0, +1}. For a binary classifier the caller can
map to {price went our way} vs not; the experiment uses the sign as a 3-class /
binarized target consistently for every feature set, so the comparison is fair.
"""
from __future__ import annotations

import numpy as np

__all__ = ["triple_barrier_labels"]


def _atr(high, low, close, n: int = 14) -> np.ndarray:
    high, low, close = map(lambda x: np.asarray(x, float), (high, low, close))
    tr = np.maximum(high - low,
                    np.maximum(np.abs(high - np.roll(close, 1)),
                               np.abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]
    atr = np.full_like(close, np.nan)
    if len(close) < n:
        return atr
    atr[n - 1] = tr[:n].mean()
    a = 1.0 / n
    for i in range(n, len(close)):
        atr[i] = atr[i - 1] + a * (tr[i] - atr[i - 1])
    return atr


def triple_barrier_labels(high, low, close, *, horizon: int = 24,
                          mult: float = 1.5, atr_n: int = 14) -> np.ndarray:
    """Per-bar label in {-1, 0, +1} from the first barrier touched.

    Barriers are +/- ``mult`` * ATR(atr_n) from the entry close, with a
    ``horizon``-bar time limit. The last ``horizon`` bars get label 0 (no full
    forward window) and should be dropped by the caller.
    """
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    close = np.asarray(close, float)
    n = len(close)
    atr = _atr(high, low, close, atr_n)
    labels = np.zeros(n, dtype=int)
    for t in range(n):
        a = atr[t]
        if not np.isfinite(a) or a <= 0 or t + horizon >= n:
            continue
        entry = close[t]
        up = entry + mult * a
        dn = entry - mult * a
        lab = 0
        for j in range(t + 1, t + horizon + 1):
            if high[j] >= up:
                lab = 1
                break
            if low[j] <= dn:
                lab = -1
                break
        if lab == 0:                          # vertical barrier: net direction
            lab = int(np.sign(close[t + horizon] - entry))
        labels[t] = lab
    return labels
