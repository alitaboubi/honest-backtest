# honest-backtest

[![CI](https://github.com/alitaboubi/honest-backtest/actions/workflows/ci.yml/badge.svg)](https://github.com/alitaboubi/honest-backtest/actions/workflows/ci.yml)

Three checks that catch the common ways a trading backtest lies. Python, one dependency (NumPy), about 200 lines.

![Histogram of 200 random strategies: the best one has a yearly Sharpe ratio of 1.57](docs/luck.svg)

Those 200 strategies toss a coin to go long or short. None of them knows anything. The best one still shows a yearly
Sharpe ratio of 1.57, and on its own it passes a 95 % significance test. If you only report that one, you have fooled
yourself.

## Try it

```bash
git clone https://github.com/alitaboubi/honest-backtest
cd honest-backtest
pip install .
python -m honest_backtest
```

```text
Best one, yearly Sharpe ratio        1.57
Confidence if you hide the others    99.9%  PASS

What luck alone gives the best       1.52
Confidence with all 200 counted      54.2%  FAIL
```

## The three checks

| The lie | The check | The question it asks |
|---|---|---|
| "I tried one strategy" | `deflated_sharpe` | Is this better than the best of everything you tried would be by luck? |
| "My timing made the money" | `placebo_test` | Does the same strategy, moved to random moments, do just as well? |
| "My signal only uses the past" | `lookahead_check` | If the future is deleted, does the past signal change? |

```python
from honest_backtest import deflated_sharpe, lookahead_check, placebo_test, strategy_returns

# position[t] is decided before period t starts, and earns returns[t]
net = strategy_returns(position, returns, cost=0.0005)

# n_trials counts every variant you looked at
deflated_sharpe(net, n_trials=40).passed

# "pass", "fail" or "inconclusive"
placebo_test(position, returns, cost=0.0005, n_trials=40).verdict

# rows whose signal used later data
lookahead_check(make_signal, prices).leaks
```

## How often are the checks wrong?

Measured on 2,000 simulated histories of 1,000 days with fat tails, where the truth is known. A worthless
strategy should pass about 5 % of the time or less; the simulation is accurate to about 1 point. Run it yourself: `python scripts/calibrate.py`.

| Truth | Test | Passes |
|---|---|---:|
| Worthless, one tried | Deflated Sharpe | 5.2 % |
| Worthless, best of 50 | Same test, the other 49 hidden | **92.2 %** |
| Worthless, best of 50 | Deflated Sharpe, all 50 counted | 0.1 % |
| Worthless timing | Placebo | 5.1 % |
| Random timing, 80 % long in a rising market | Sharpe ratio alone | **87.6 %** |
| Random timing, 80 % long in a rising market | Placebo | 5.6 % |
| Real skill, yearly Sharpe about 1.3 | Placebo | 81.2 % |
| Real skill, one tried | Deflated Sharpe | 81.7 % |
| Real skill, 50 tried | Deflated Sharpe | **8.8 %** |

The last row is the price. After 50 tries, four years of daily data are not enough to recognise a strategy that really
works. The way out is fewer tries and more data, not a softer test.

## On real data

[A famous moving-average rule on 98 years of US stock returns](examples/MOVING_AVERAGES.md): ten published versions,
tested before and after they were published, with the rules written before the first run. It passes before and narrowly
fails after. The run also exposed a weakness in the placebo test, which is explained there.

## What it does not do

- It cannot know how many variants you tried. You have to count them, including the ones you deleted.
- It treats the trials as independent. Fifty versions of the same idea count for less than fifty, so the test is then
  stricter than it needs to be.
- `lookahead_check` reads the signal function only. It cannot see a leak already in the data (delisted companies left
  out, figures revised later) or a trade made on the same bar that produced the signal.
- `placebo_test` is too strict when `min_shift` is shorter than the time your signal looks back: some copies then trade
  on their own future.
- The deflated Sharpe ratio assumes returns that do not depend on the previous ones. Overlapping holding periods make
  it too generous.
- Passing all three is a reason to keep testing, not a reason to trade. This is not investment advice.

## Sources

- D. Bailey and M. López de Prado, *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and
  Non-Normality*, Journal of Portfolio Management, 2014.
- The placebo test is a circular-shift permutation test, a standard way to break the link between two time series while
  keeping each one intact.

## How it was made

Written with Claude Code, under my direction. The table above is the acceptance test: a check that does not hold its
error rate on data where the truth is known does not ship.

MIT License. Part of the same work as [QOS](https://qosmind.com/research/).
