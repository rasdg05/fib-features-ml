# I trade with Fibonacci levels. So I tested whether they actually predict anything.

*A short, honest write-up of the experiment in this repo. TL;DR: on 5-minute
BTC, they don't — and the interesting part is how carefully you have to set up
the test before you're allowed to believe that answer.*

---

## The setup

I've spent years reading charts with the usual technical-analysis toolkit:
Fibonacci retracements, "optimal trade entry" pockets (the 0.618–0.786 zone),
premium/discount, change-of-character, leg symmetry. It works on a chart the way
a lot of things work on a chart — in hindsight, with a cursor.

The uncomfortable question a quant is supposed to ask is: *does any of this carry
predictive information a model can use, out of sample, that a boring baseline
doesn't already have?* Not "can I find a chart where the 0.618 held." That's
always yes. The question is whether it survives an honest test.

So I built one.

## How to not fool yourself (the whole ballgame)

Four decisions do all the work here, and getting any of them wrong manufactures
a fake edge:

1. **Causal features.** Every feature is computed from past/current bars only.
   Swing pivots are only used once their right shoulder has printed — a pivot
   "at" bar *t* isn't available until *t + strength*. There's a test that
   appends future bars and asserts nothing already computed changes.

2. **Honest labels.** Not "next bar up/down" (that's mostly microstructure
   noise). I use **triple-barrier** labels: from each bar, does price hit
   +1.5·ATR, −1.5·ATR, or the time limit first? That's a target with a real
   profit/stop geometry.

3. **Leakage-safe evaluation.** **Purged walk-forward** with an embargo ≥ the
   label horizon, so a training bar's forward-looking label window can't overlap
   the test period. Train is always strictly before test.

4. **Importance that can't cheat.** Not a tree's built-in "gain" (which happily
   rewards a feature for splitting on noise). **Out-of-sample MDA** (Mean
   Decrease Accuracy): permute one feature's column *in the test fold* and
   measure how much OOS accuracy drops. No drop → no evidence it matters.

The control is a plain set of price/vol/RSI/MA features. If Fibonacci features
can't beat that, they add nothing.

## The result

BTCUSDT, 5-minute, 45 days of public Binance Vision data. Gradient-boosted trees.

| feature set     | out-of-sample AUC |
|-----------------|------------------:|
| baseline only   |            0.506  |
| baseline + fib  |            0.499  |

Both are a coin flip. Adding 14 Fibonacci features doesn't help — it *very
slightly hurts*, which is exactly what adding noise columns does to a model that
has nothing to learn. Out-of-sample MDA puts everything in the noise band. The
single most important *fib* feature is the distance to the **0.618 level** — the
golden ratio, the one every Fibonacci trader swears by — at an MDA of +0.0025.
Cute. Not an edge.

## Why I trust the null (and why the sanity test matters)

A null result is only interesting if the experiment *could* have found something.
So the repo ships a sanity check: a synthetic price series with a **planted,
causal, OTE-conditioned drift** — I make the next-bar drift positive whenever the
previous bar closed in the 0.618–0.786 pocket. With that edge switched on, OOS
AUC jumps well above 0.5 and the Fibonacci features climb the MDA ranking; with
it off, everything sits at chance.

So the pipeline detects a Fibonacci edge *when one is really there*. On real
5-minute BTC, it isn't. That's a finding, not a bug.

## The honest caveats

- **One asset, one timeframe, one label geometry.** This is not "Fibonacci is
  useless everywhere." It's "no measurable edge here, this way." Different
  horizon, different market, different barrier width — run your own cut; the CLI
  is one command.
- **Directional prediction is the hardest target.** Fibonacci levels might still
  matter for *where* to place stops or *how* to size — this experiment only asks
  whether they predict direction.
- **Features are simple by design.** Fancier encodings (confluence across
  timeframes, level "freshness") could carry more. I kept them faithful and
  plain on purpose, so a positive result couldn't hide in feature-engineering
  cleverness.

## Why bother publishing a null

Because the alternative is what most of this genre does: try enough cuts, find
the one where the golden ratio "works," post the equity curve, skip the
multiple-testing correction. The Deflated-Sharpe / purged-CV machinery exists
precisely to stop that, and turning it on your *own* favourite indicator — and
reporting what it says — is the whole point.

I'd rather be the person who tested their edge honestly and found it wasn't there
than the person who never checked.

---

**Code, tests, and the CLI to reproduce every number:**
[github.com/rasdg05/fib-features-ml](https://github.com/rasdg05/fib-features-ml).
Companion project on regime detection, evaluated with the same discipline:
[regime-lab](https://github.com/rasdg05/regime-lab).
