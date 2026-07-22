"""Baseline features — the control the Fibonacci features must beat.

If a model with fib features doesn't out-predict a model with only these plain,
uncontroversial features, the fib features add nothing. Keeping the baseline
strong (and causal) is what makes the comparison honest: it's easy to look good
against a weak control.

All features use only past/current bars.
"""
from __future__ import annotations

import numpy as np

__all__ = ["baseline_feature_names", "extract_baseline_features"]


def baseline_feature_names() -> list[str]:
    return [
        "ret_1", "ret_5", "ret_15",
        "vol_20", "vol_60",
        "rsi_14",
        "ma_dist_20", "ma_dist_50",
        "range_atr", "hl_range",
    ]


def _rsi(close: np.ndarray, n: int = 14) -> np.ndarray:
    close = np.asarray(close, float)
    d = np.diff(close, prepend=close[0])
    up = np.where(d > 0, d, 0.0)
    dn = np.where(d < 0, -d, 0.0)
    rma_up = np.full_like(close, np.nan)
    rma_dn = np.full_like(close, np.nan)
    if len(close) <= n:
        return np.full_like(close, 50.0)
    rma_up[n] = up[1:n + 1].mean()
    rma_dn[n] = dn[1:n + 1].mean()
    a = 1.0 / n
    for i in range(n + 1, len(close)):
        rma_up[i] = rma_up[i - 1] + a * (up[i] - rma_up[i - 1])
        rma_dn[i] = rma_dn[i - 1] + a * (dn[i] - rma_dn[i - 1])
    rs = rma_up / np.where(rma_dn == 0, np.nan, rma_dn)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi[np.isnan(rsi)] = 50.0
    return rsi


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


def _logret(close: np.ndarray, k: int) -> np.ndarray:
    close = np.asarray(close, float)
    out = np.full_like(close, np.nan)
    out[k:] = np.log(np.clip(close[k:], 1e-12, None)) - np.log(np.clip(close[:-k], 1e-12, None))
    return out


def _roll_std(x: np.ndarray, n: int) -> np.ndarray:
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    for t in range(n, len(x) + 1):
        w = x[t - n:t]
        out[t - 1] = np.std(w, ddof=1)
    return out


def _ma_dist(close: np.ndarray, n: int) -> np.ndarray:
    close = np.asarray(close, float)
    out = np.full_like(close, np.nan)
    for t in range(n, len(close) + 1):
        ma = close[t - n:t].mean()
        out[t - 1] = (close[t - 1] - ma) / ma if ma else np.nan
    return out


def extract_baseline_features(open_, high, low, close) -> dict[str, np.ndarray]:
    close = np.asarray(close, float)
    r1 = _logret(close, 1)
    atr = _atr(high, low, close, 14)
    F = {
        "ret_1": r1,
        "ret_5": _logret(close, 5),
        "ret_15": _logret(close, 15),
        "vol_20": _roll_std(r1, 20),
        "vol_60": _roll_std(r1, 60),
        "rsi_14": _rsi(close, 14),
        "ma_dist_20": _ma_dist(close, 20),
        "ma_dist_50": _ma_dist(close, 50),
        "range_atr": (np.asarray(high, float) - np.asarray(low, float)) /
                     np.where((atr == 0) | ~np.isfinite(atr), np.nan, atr),
        "hl_range": (np.asarray(high, float) - np.asarray(low, float)) /
                    np.clip(close, 1e-12, None),
    }
    return F
