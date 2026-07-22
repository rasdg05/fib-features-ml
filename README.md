# fib-features-ml

**Do Fibonacci and market-structure features actually predict anything — or do
they just look meaningful on a chart?**

This repo takes the technical-analysis toolkit its author trades on (Fibonacci
retracements, "optimal trade entry" zones, premium/discount, leg symmetry,
change-of-character) and subjects it to the test it usually never gets: a
**rigorous, leakage-safe, out-of-sample** measurement of whether those features
add predictive power *beyond a plain price/vol/RSI baseline*.

The interesting part is not "my fib levels are magic." It's the opposite — the
willingness to run the honest experiment and **report whatever it says**,
including a null result, with the multiple-testing-aware machinery to back it up.

> **Result on 5-minute BTC (45 days, public data):** neither the baseline nor the
> Fibonacci features predict triple-barrier direction meaningfully — out-of-sample
> AUC is ~0.50 either way, and **adding fib features does not improve OOS AUC**
> (uplift −0.007). Out-of-sample MDA puts every feature in the noise band; the
> single most important *fib* feature is **distance to the 0.618 level** (the
> golden ratio), which is a nice nod to the framework but is not, on this cut, a
> real edge. Reported straight, not p-hacked.

---

## How the question is answered

1. **Features (causal, from OHLC).**
   * *Fibonacci / structure* (`fibfeatures/features.py`): retracement position
     inside the last confirmed swing leg, premium/discount, distance to each of
     {0.382, 0.5, 0.618, 0.705, 0.786}, in-OTE flag (0.618–0.786 pocket),
     confluence, **leg symmetry** (consecutive swing-length ratio), CHoCH,
     displacement.
   * *Baseline* (`fibfeatures/baseline_features.py`): returns, realized vol,
     RSI, MA-distance, range — the plain control the fib features must beat.
   * Every feature is verified causal by a test that appends future bars and
     checks nothing already computed changes.

2. **Labels — triple-barrier** (`labeling.py`, López de Prado AFML ch. 3): for
   each bar, which comes first over the next `horizon` bars — a +1.5·ATR target,
   a −1.5·ATR stop, or the time limit? A far more honest target than "next bar
   up/down".

3. **Evaluation — purged walk-forward** (`model.py`): train strictly before
   test, with an embargo ≥ the label horizon so overlapping labels can't leak.
   Gradient-boosted trees (LightGBM if installed, else sklearn
   `HistGradientBoostingClassifier`).

4. **Importance — out-of-sample MDA** (`importance.py`): Mean-Decrease-Accuracy —
   permute one feature's column in the *test* fold and measure the OOS accuracy
   drop. Unlike a tree's built-in "gain", this can't reward a feature for
   splitting on noise. Optional SHAP cross-check.

The **incremental** question (does baseline+fib beat baseline-only OOS?) and the
**attribution** question (which features carry it?) are both answered on the same
leakage-safe folds.

---

## Results

### Real data — BTCUSDT, 5-minute, 45 days (Binance Vision, public)

Triple-barrier labels (horizon 24 bars, ±1.5·ATR). Purged walk-forward, 5 folds,
embargo 48. Reproduce with `python scripts/run_experiment.py --symbol BTCUSDT --days 45`.

| feature set        | OOS AUC |
|--------------------|--------:|
| baseline only      |  0.506  |
| baseline + fib     |  0.499  |

Both are a coin flip. Adding 14 Fibonacci features **does not help** — it very
slightly hurts, the signature of adding noise columns to a model that already
has nothing to learn. Top out-of-sample MDA (accuracy drop when the feature is
shuffled; all tiny, all near the noise band):

| feature              | group    |     MDA |
|----------------------|----------|--------:|
| hl_range             | baseline | +0.0039 |
| ma_dist_20           | baseline | +0.0028 |
| **fib_dist_0618**    | **fib**  | **+0.0025** |
| range_atr            | baseline | +0.0022 |
| fib_dist_05          | fib      | +0.0016 |
| fib_leg_symmetry     | fib      | +0.0015 |
| …                    | …        |    …    |
| fib_in_ote           | fib      | +0.0000 |
| fib_confluence       | fib      | +0.0000 |

**Honest reading:** on 5-minute BTC direction, there is no edge here — for
*either* feature set — once you label realistically and evaluate without leakage.
That the golden-ratio distance is the top fib feature is a fun footnote, not a
signal. The value of this repo is the method: it would have caught an edge if one
existed (see the sanity test), and it refuses to manufacture one that doesn't.

### Sanity — the pipeline *does* detect a fib edge when one is really there

`test_experiment_recovers_planted_fib_edge` plants a causal, OTE-conditioned
drift into synthetic OHLC. With the edge on, OOS AUC jumps from ~0.50 to well
above it and fib features climb the MDA ranking; with it off, everything sits at
chance. So the null result on real data is a *finding*, not a broken pipeline.

Results vary by asset, horizon, and barrier width — run your own cut.

---

## Install & run

```bash
pip install -e ".[dev]"                    # numpy + sklearn + lightgbm + pytest
pytest -q                                   # 12 tests: causality, no-leakage, labels, sanity

python scripts/run_experiment.py --symbol BTCUSDT --days 45      # real data
python scripts/run_experiment.py --synthetic --ote-edge 0.004    # the planted-edge demo
```

Core pipeline needs only **numpy** + **scikit-learn**. `lightgbm` and `shap` are
optional extras.

---

## Layout

```
fibfeatures/
  swings.py            # causal swing/pivot detection
  features.py          # ★ Fibonacci / structure features (retracement, OTE, confluence, leg symmetry, CHoCH)
  baseline_features.py # plain price/vol/RSI control set
  labeling.py          # triple-barrier labels
  dataset.py           # assemble aligned (X_base, X_fib, y)
  model.py             # GBM + purged walk-forward CV + AUC
  importance.py        # out-of-sample MDA (+ optional SHAP)
  experiment.py        # baseline vs baseline+fib, and the MDA ranking
  data.py              # Binance Vision loader + synthetic OHLC with a plantable edge
scripts/run_experiment.py
tests/                 # causality, no-leakage, label correctness, edge-recovery sanity
```

## Companion project

Regime detection, benchmarked with the same honesty (purged walk-forward +
Deflated Sharpe): **[regime-lab](https://github.com/rasdg05/regime-lab)**.

## License

MIT.
