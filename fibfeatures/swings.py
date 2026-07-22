"""Swing (pivot) detection — the scaffolding every Fibonacci feature stands on.

A swing high is a bar whose high is the largest in a +/- ``strength``-bar
window; a swing low is the symmetric case on lows. Everything downstream — the
retracement legs, the premium/discount split, "optimal trade entry" zones, leg
symmetry — is defined relative to these pivots, so we keep the detection
explicit, causal, and boring on purpose.

Causality note
--------------
A pivot at bar ``i`` can only be *confirmed* once ``strength`` more bars have
printed (you need to see the right shoulder). ``confirmed_pivots`` returns, for
every bar ``t``, the most recent pivot that was already confirmable at ``t`` —
so features built from it never peek into the future. The naive ``find_pivots``
(used for plotting / offline analysis) does not enforce that and is clearly
labelled.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Pivot", "find_pivots", "confirmed_pivot_series"]


@dataclass(frozen=True)
class Pivot:
    index: int
    price: float
    kind: str          # "high" or "low"


def find_pivots(high: np.ndarray, low: np.ndarray, strength: int = 3) -> list[Pivot]:
    """All swing highs/lows (NON-causal: uses both shoulders). For analysis/plots.

    A bar is a swing high if its high is >= every high within +/- strength, and
    strictly greater than at least one neighbour (rules out flat plateaus).
    """
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    n = len(high)
    pivots: list[Pivot] = []
    for i in range(strength, n - strength):
        win_h = high[i - strength:i + strength + 1]
        win_l = low[i - strength:i + strength + 1]
        if high[i] >= win_h.max() and high[i] > min(high[i - 1], high[i + 1]):
            pivots.append(Pivot(i, float(high[i]), "high"))
        elif low[i] <= win_l.min() and low[i] < max(low[i - 1], low[i + 1]):
            pivots.append(Pivot(i, float(low[i]), "low"))
    return pivots


def confirmed_pivot_series(high: np.ndarray, low: np.ndarray, strength: int = 3):
    """Causal pivots: index arrays of the last confirmed swing high/low at each bar.

    Returns two int arrays ``(last_high_idx, last_low_idx)`` of length ``n``.
    Entry ``t`` holds the index of the most recent pivot whose right shoulder had
    already completed by bar ``t`` (i.e. pivot index + strength <= t), or -1
    before any pivot is available. This is what feature code should use.
    """
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    n = len(high)
    last_high = np.full(n, -1, dtype=int)
    last_low = np.full(n, -1, dtype=int)
    cur_high = cur_low = -1
    # a pivot centred at i is confirmable at bar i+strength
    for t in range(n):
        i = t - strength
        if i >= strength and i < n - strength:
            win_h = high[i - strength:i + strength + 1]
            win_l = low[i - strength:i + strength + 1]
            if high[i] >= win_h.max() and high[i] > min(high[i - 1], high[i + 1]):
                cur_high = i
            elif low[i] <= win_l.min() and low[i] < max(low[i - 1], low[i + 1]):
                cur_low = i
        last_high[t] = cur_high
        last_low[t] = cur_low
    return last_high, last_low
