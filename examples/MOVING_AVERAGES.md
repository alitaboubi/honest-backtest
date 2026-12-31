# A famous rule on 98 years of real data

"Hold stocks while the price is above its moving average, otherwise hold cash." In 1992 Brock, Lakonishok and LeBaron
tested ten versions of this rule on the Dow Jones index and reported that they worked. This example puts the same ten
through the three checks, on the sixty years before the paper and on the years after it.

```bash
python -m examples.moving_averages   # downloads about 180 KB the first time
```

## Rules, written before the first run

- **Data:** daily US stock market return and Treasury bill rate from the Kenneth R. French data library. The strategy is
  scored on what it earns above Treasury bills.
- **Strategies:** the ten rules of the paper: short and long average of (1, 50), (1, 150), (5, 150), (1, 200) and
  (2, 200) days, each with a band of 0 % and of 1 %. Hold stocks when the short average is above the long one by more
  than the band, otherwise Treasury bills.
- **Timing:** the signal is seen at one close and traded at the next close.
- **Cost:** 0.10 % of the amount traded, each way.
- **Before the paper:** July 1926 to December 1986. The rule with the best Sharpe ratio is chosen here, and all ten
  are counted.
- **After the paper:** January 1993 to December 2024. Only the rule chosen above is tested, so one is counted.
- **Pass:** the rule must pass all three checks at 95 %. Nothing is changed after the first run.
- **Expected:** a pass before, a fail after. This is not a blind test: later studies already reported that the rules
  stopped working.
- **Also shown, not used for the verdict:** the stock market itself, and the same rule traded at the very close that
  gives the signal.

## Result

| | Before the paper, 1927 to 1986 | After the paper, 1993 to 2024 |
|---|---:|---:|
| Best rule, yearly Sharpe ratio | 0.70 | 0.53 |
| Stock market, always held | 0.41 | 0.51 |
| Deflated Sharpe | 100.0 % PASS | 99.8 % PASS |
| Placebo, p value (pass mark) | 0.0034 (0.005) PASS | 0.0578 (0.050) **FAIL** |
| Look-ahead | PASS | PASS |
| **All three, as written above** | **PASS** | **FAIL** |

The best rule before the paper is price against its 150-day average with a 1 % band. The first eight
months of data only fill the longest average, so scoring starts in March 1927.

After the paper the rule earns about the same per unit of risk as holding stocks all the time. The deflated Sharpe
ratio still passes, because it asks "is this better than zero?" and stocks went up. The placebo asks the harder
question: does the timing add anything?

## What this run found wrong in the placebo test

Both placebo results sit close to their pass mark, so they were recomputed with every possible shift instead of a
random 5,000. The first one changed sides: 0.0059, a fail. The reason was not chance alone. All 94 copies that beat the
rule were the rule moved *earlier*, by 20 to 117 days. The rule reacts to the last 150 days, so a copy moved 20 days
earlier buys before the rise that triggers it. It is not a worthless copy. It is a copy that has seen the future.

Leaving out every shift shorter than the rule's memory (150 days, plus 2 to trade) gives:

| Placebo, p value | Before (pass mark 0.005) | After (pass mark 0.050) |
|---|---:|---:|
| As written, 5,000 random shifts | 0.0034 PASS | 0.0578 FAIL |
| Every shift | 0.0059 FAIL | 0.0580 FAIL |
| Every shift longer than the rule's memory | 0.0001 PASS | 0.0392 PASS |

The last row is the better test, but it was chosen after seeing the result, so it does not replace the verdict above.

## What can be said

- **Before the paper:** the timing carried information. With the flaw removed, no copy did as well.
- **After the paper:** not settled. The verdict moves from fail to pass with one reasonable change, and the rule did
  hardly better than holding stocks. That is not a result to trade on.
- **For the tool:** when a signal looks back `n` days, set `min_shift` above `n`. The documentation now says so.

## Limits

- The paper tested 26 rules; only its ten rules of this type are used here. It used the Dow Jones index without
  dividends, went long and short, and left costs out of its tests. This example uses the whole US market with dividends
  and holds Treasury bills instead of going short.
- Trading cost far more than 0.10 % for much of the first period, and nobody could buy the whole market in one trade.
- Before index funds, many small stocks did not trade every day. This makes an index look smoother and easier to follow
  than it was. Trading one close later reduces the effect but does not remove it.
- The library revises its data, so later downloads can give slightly different numbers. These come from the file of
  8 December 2026 (sha256 `22ddbe90cb8a1408...`).

This is not investment advice.

## Sources

- W. Brock, J. Lakonishok and B. LeBaron, *Simple Technical Trading Rules and the Stochastic Properties of Stock
  Returns*, Journal of Finance 47(5), 1992.
- R. Sullivan, A. Timmermann and H. White, *Data-Snooping, Technical Trading Rule Performance, and the Bootstrap*,
  Journal of Finance 54(5), 1999. They found that the best rule did not hold up on 1987 to 1996.
- Data: [Kenneth R. French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html).
  The library does not allow redistribution, so the script downloads the file and this repository does not contain it.
