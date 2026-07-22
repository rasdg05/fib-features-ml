"""Public OHLC loader (Binance Vision) + a synthetic OHLC generator for tests.

Same idea as the sibling regime-lab repo: real, reproducible, no API key. The
synthetic generator embeds a *deliberately fake* dependency of the label on one
Fibonacci feature, so the tests can prove the pipeline (a) extracts that feature
and (b) the importance analysis actually surfaces it — without needing the
network.
"""
from __future__ import annotations

import csv
import io
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

__all__ = ["OHLC", "load_binance_vision_ohlc", "synthetic_ohlc"]

_BINANCE_VISION = "https://data.binance.vision/data/futures/um/daily/klines"


@dataclass
class OHLC:
    ts: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

    def __len__(self) -> int:
        return len(self.close)


def _read_zip(raw: bytes) -> list[tuple[int, float, float, float, float]]:
    rows = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        with zf.open(zf.namelist()[0]) as fh:
            for r in csv.reader(io.TextIOWrapper(fh, encoding="utf-8")):
                if not r or not r[0].lstrip("-").isdigit():
                    continue
                rows.append((int(r[0]), float(r[1]), float(r[2]),
                             float(r[3]), float(r[4])))     # t, o, h, l, c
    return rows


def load_binance_vision_ohlc(symbol="BTCUSDT", start: date | None = None,
                             end: date | None = None, interval="5m",
                             timeout=60) -> OHLC:
    if end is None:
        end = date.today() - timedelta(days=1)
    if start is None:
        start = end - timedelta(days=13)
    acc: list[tuple] = []
    d = start
    while d <= end:
        url = f"{_BINANCE_VISION}/{symbol}/{interval}/{symbol}-{interval}-{d.isoformat()}.zip"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                acc.extend(_read_zip(r.read()))
        except Exception as e:      # noqa: BLE001
            print(f"[data] skip {symbol} {d}: {e}")
        d += timedelta(days=1)
    if not acc:
        raise RuntimeError(f"no klines for {symbol} {start}..{end}")
    acc.sort(key=lambda x: x[0])
    arr = np.asarray(acc, dtype=float)
    return OHLC(ts=arr[:, 0].astype(np.int64), open=arr[:, 1], high=arr[:, 2],
                low=arr[:, 3], close=arr[:, 4])


def synthetic_ohlc(n: int = 6000, seed: int = 0, ote_edge: float = 0.0) -> OHLC:
    """Random-walk OHLC. If ``ote_edge`` > 0, the next-bar drift is nudged up
    whenever the *previous* bar closed inside a 0.618-0.786 retracement pocket of
    the last 50-bar range — a planted, causal dependence on the OTE feature that
    the importance test can try to recover.
    """
    rng = np.random.default_rng(seed)
    close = np.empty(n)
    close[0] = 100.0
    high = np.empty(n)
    low = np.empty(n)
    open_ = np.empty(n)
    for t in range(1, n):
        drift = 0.0
        if ote_edge > 0 and t > 50:
            w = close[t - 50:t]
            r = (close[t - 1] - w.min()) / max(w.max() - w.min(), 1e-9)
            if 0.618 <= r <= 0.786:
                drift = ote_edge
        close[t] = close[t - 1] * (1.0 + drift + rng.normal(0, 0.004))
    open_[0] = close[0]
    open_[1:] = close[:-1]
    noise = np.abs(rng.normal(0, 0.002, n)) * close
    high = np.maximum(open_, close) + noise
    low = np.minimum(open_, close) - noise
    ts = np.arange(n, dtype=np.int64) * 300_000
    return OHLC(ts=ts, open=open_, high=high, low=low, close=close)
