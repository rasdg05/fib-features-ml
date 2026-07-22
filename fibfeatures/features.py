"""Fibonacci / market-structure features, computed causally from OHLC.

These encode the trader's-eye view that the FQ framework trades on, expressed as
plain numbers a gradient-boosted tree can chew on. The whole point of the repo is
to test — honestly, out of sample — whether ANY of this carries predictive
signal *beyond* a plain price/vol/RSI baseline. So the extraction here is
deliberately faithful to how the concepts are usually defined, and deliberately
free of look-ahead:

* **retracement position** — where price sits inside the last confirmed swing
  leg, as a fraction in [0, 1] (0 = leg low, 1 = leg high).
* **premium / discount** — ICT's split of that leg at 0.5; below = discount,
  above = premium. We emit the signed distance from the midpoint.
* **distance to fib levels** — |retracement - level| for the classic levels
  {0.382, 0.5, 0.618, 0.705, 0.786}. 0.618-0.786 is the "OTE" (optimal trade
  entry) discount pocket for longs.
* **in_ote** — 1 if price is inside the 0.618-0.786 pocket.
* **confluence** — how many fib levels sit within a tolerance of the current
  price (levels of the current leg *and* the prior leg), a proxy for "stacked"
  structure.
* **leg symmetry** — ratio of the current leg's length to the previous leg's
  (wave symmetry); ~1 means balanced legs.
* **CHoCH** — change-of-character flag: price breaking the last opposing pivot,
  a minimal structure-shift signal.
* **displacement** — size of the latest bar's range vs recent average (an
  impulse proxy).

Reference concepts: Fibonacci retracement (classic TA); ICT premium/discount &
OTE (Inner Circle Trader); change-of-character / market-structure-shift (SMC).
"""
from __future__ import annotations

import numpy as np

from .swings import confirmed_pivot_series

__all__ = ["FIB_LEVELS", "OTE_LOW", "OTE_HIGH", "fib_feature_names",
           "extract_fib_features"]

FIB_LEVELS = (0.382, 0.5, 0.618, 0.705, 0.786)
OTE_LOW, OTE_HIGH = 0.618, 0.786


def fib_feature_names() -> list[str]:
    names = ["fib_retracement", "fib_pd_signed", "fib_in_ote", "fib_confluence",
             "fib_leg_symmetry", "fib_choch", "fib_displacement",
             "fib_leg_direction", "fib_dist_to_nearest"]
    names += [f"fib_dist_{str(lv).replace('.', '')}" for lv in FIB_LEVELS]
    return names


def _rma(x: np.ndarray, n: int) -> np.ndarray:
    """Wilder's running mean (causal), used for the displacement baseline."""
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    if len(x) < n:
        return out
    out[n - 1] = x[:n].mean()
    alpha = 1.0 / n
    for i in range(n, len(x)):
        out[i] = out[i - 1] + alpha * (x[i] - out[i - 1])
    return out


def extract_fib_features(open_, high, low, close, *, strength: int = 3,
                         tol: float = 0.03) -> dict[str, np.ndarray]:
    """Return a dict of per-bar Fibonacci feature arrays (all causal, same length).

    ``tol`` is the confluence tolerance in retracement-fraction units.
    """
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    close = np.asarray(close, float)
    n = len(close)
    last_high, last_low = confirmed_pivot_series(high, low, strength=strength)

    F = {name: np.full(n, np.nan) for name in fib_feature_names()}
    tr = np.maximum(high - low,
                    np.maximum(np.abs(high - np.roll(close, 1)),
                               np.abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]
    atr = _rma(tr, 14)

    # ordered history of confirmed pivot prices (in confirmation order), so
    # consecutive-leg symmetry uses the real prior leg, not the current one.
    pivot_prices: list[float] = []
    prev_hi, prev_lo = -1, -1
    for t in range(n):
        hi_i, lo_i = last_high[t], last_low[t]
        # append newly confirmed pivots to the history
        if hi_i != prev_hi and hi_i >= 0:
            pivot_prices.append(float(high[hi_i]))
            prev_hi = hi_i
        if lo_i != prev_lo and lo_i >= 0:
            pivot_prices.append(float(low[lo_i]))
            prev_lo = lo_i
        if hi_i < 0 or lo_i < 0:
            continue
        hi_p, lo_p = high[hi_i], low[lo_i]
        leg = hi_p - lo_p
        if leg <= 0:
            continue
        # retracement position of the close inside the [low, high] leg
        r = float(np.clip((close[t] - lo_p) / leg, 0.0, 1.0))
        F["fib_retracement"][t] = r
        F["fib_pd_signed"][t] = r - 0.5                     # >0 premium, <0 discount
        F["fib_in_ote"][t] = 1.0 if OTE_LOW <= r <= OTE_HIGH else 0.0
        F["fib_leg_direction"][t] = 1.0 if hi_i > lo_i else -1.0
        # distances to each fib level
        dists = []
        for lv in FIB_LEVELS:
            d = abs(r - lv)
            F[f"fib_dist_{str(lv).replace('.', '')}"][t] = d
            dists.append(d)
        F["fib_dist_to_nearest"][t] = float(min(dists))
        # confluence: how many fib levels of the current leg sit within tol of price
        F["fib_confluence"][t] = float(sum(1 for lv in FIB_LEVELS if abs(r - lv) <= tol))
        # leg symmetry: last leg vs the leg before it (consecutive swing lengths)
        if len(pivot_prices) >= 3:
            cur_leg = abs(pivot_prices[-1] - pivot_prices[-2])
            prv_leg = abs(pivot_prices[-2] - pivot_prices[-3])
            F["fib_leg_symmetry"][t] = float(cur_leg / prv_leg) if prv_leg > 0 else np.nan
        # CHoCH: close breaks the opposing prior pivot
        choch = 0.0
        if hi_i > lo_i and close[t] < lo_p:      # up-leg, but broke the swing low
            choch = -1.0
        elif lo_i > hi_i and close[t] > hi_p:    # down-leg, but broke the swing high
            choch = 1.0
        F["fib_choch"][t] = choch
        # displacement: current bar range vs ATR
        if atr[t] and np.isfinite(atr[t]) and atr[t] > 0:
            F["fib_displacement"][t] = float((high[t] - low[t]) / atr[t])

    return F
