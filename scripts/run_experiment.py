#!/usr/bin/env python3
"""Run the fib-vs-baseline experiment on public Binance Vision data.

    python scripts/run_experiment.py --symbol BTCUSDT --days 45
    python scripts/run_experiment.py --synthetic --ote-edge 0.004   # sanity demo

Prints the purged walk-forward OOS AUC for baseline vs baseline+fib, and the
out-of-sample MDA ranking (which features actually matter). No API key needed.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import date, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fibfeatures.data import load_binance_vision_ohlc, synthetic_ohlc
from fibfeatures.dataset import build_dataset
from fibfeatures.experiment import run_experiment


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--days", type=int, default=45)
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--mult", type=float, default=1.5)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--embargo", type=int, default=48)
    ap.add_argument("--n-repeats", type=int, default=5)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--ote-edge", type=float, default=0.004,
                    help="planted OTE edge for --synthetic")
    args = ap.parse_args()

    if args.synthetic:
        o = synthetic_ohlc(n=10000, seed=1, ote_edge=args.ote_edge)
        print(f"synthetic OHLC: {len(o)} bars (planted OTE edge = {args.ote_edge})")
    else:
        end = date.today() - timedelta(days=2)
        start = end - timedelta(days=args.days)
        o = load_binance_vision_ohlc(args.symbol, start, end, "5m")
        print(f"{args.symbol} 5m: {len(o)} bars (~{len(o)/288:.0f} days) {start}..{end}")

    ds = build_dataset(o, horizon=args.horizon, mult=args.mult)
    res = run_experiment(ds, n_splits=args.n_splits, embargo=args.embargo,
                         min_train=max(1500, len(ds.y) // (args.n_splits + 2)),
                         n_repeats=args.n_repeats)

    print(f"\nrows={res['n_rows']}  base_rate={res['base_rate']:.3f}  "
          f"folds={res['n_folds']}")
    print(f"OOS AUC  baseline        = {res['auc_baseline']:.4f}")
    print(f"OOS AUC  baseline + fib  = {res['auc_baseline_plus_fib']:.4f}  "
          f"(uplift {res['auc_uplift']:+.4f})")
    print(f"fib features in MDA top-10 = {res['fib_in_top10']}/10\n")

    print(f"{'feature':24} {'group':9} {'MDA (OOS acc drop)':>18}")
    print("-" * 54)
    for r in res["mda"]:
        print(f"{r['feature']:24} {r['group']:9} {r['mda_mean']:+18.4f}")


if __name__ == "__main__":
    main()
