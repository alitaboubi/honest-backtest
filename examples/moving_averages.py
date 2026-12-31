"""python -m examples.moving_averages: ten published moving-average rules, before and after they were published.

The rules of the test are in MOVING_AVERAGES.md. They were written before the first run. The last line printed for
each period was added after it.
"""

import io
import math
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from honest_backtest import deflated_sharpe, lookahead_check, placebo_test, sharpe, strategy_returns

URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
CACHE = Path(__file__).resolve().parent / "data" / "us_market_daily.zip"
RULES = [(short, long, band) for short, long in ((1, 50), (1, 150), (5, 150), (1, 200), (2, 200)) for band in (0.0, 0.01)]
COST = 0.001
YEAR = 252
BEFORE, AFTER = (19260701, 19861231), (19930101, 20241231)


def parse(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dates (yyyymmdd), market return above Treasury bills, and Treasury bill return, as fractions."""
    lines = [line.split(",") for line in text.splitlines()]
    header = next((row for row in lines if "Mkt-RF" in [cell.strip() for cell in row]), None)
    if header is None:
        raise ValueError("no Mkt-RF column: the file format has changed")
    names = [cell.strip() for cell in header]
    rows = [row for row in lines if len(row) == len(names) and row[0].strip().isdigit() and len(row[0].strip()) == 8]
    if not rows:
        raise ValueError("no daily rows found")
    dates = np.array([int(row[0]) for row in rows])
    excess, bills = (np.array([float(row[names.index(name)]) for row in rows]) for name in ("Mkt-RF", "RF"))
    if (np.diff(dates) <= 0).any():
        raise ValueError("dates are not in order")
    if min(excess.min(), bills.min()) <= -99:  # the library writes missing values as -99.99 or -999
        raise ValueError("missing values in the data")
    return dates, excess / 100, bills / 100


def load() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not CACHE.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            content = response.read()
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(content)
    with zipfile.ZipFile(io.BytesIO(CACHE.read_bytes())) as archive:
        return parse(archive.read(archive.namelist()[0]).decode("latin-1"))


def average(prices: np.ndarray, days: int) -> np.ndarray:
    """Mean of the last ``days`` prices, today included; NaN until there are enough."""
    total = np.concatenate([[0.0], np.cumsum(prices)])
    out = np.full(len(prices), np.nan)
    out[days - 1 :] = (total[days:] - total[:-days]) / days
    return out


def signal(prices: np.ndarray, short: int, long: int, band: float) -> np.ndarray:
    """1 to hold stocks, 0 to hold Treasury bills, known at the close of each day."""
    return (average(prices, short) > (1 + band) * average(prices, long)).astype(float)


def delay(values: np.ndarray, days: int) -> np.ndarray:
    return np.concatenate([np.zeros(days), values[:-days]])


def main() -> None:
    dates, excess, bills = load()
    prices = np.cumprod(1 + excess + bills)
    warm = np.arange(len(dates)) >= 201  # every rule starts on the same day
    names = {rule: f"({rule[0]}, {rule[1]}) days, band {rule[2]:.0%}" for rule in RULES}
    # Row t earns from close t-1 to close t. Seen at close t-2, traded at close t-1: two rows later.
    positions = {rule: delay(signal(prices, *rule), 2) for rule in RULES}
    year = math.sqrt(YEAR)
    word = lambda passed: "PASS" if passed else "FAIL"

    first = warm & (dates >= BEFORE[0]) & (dates <= BEFORE[1])
    scores = {rule: sharpe(strategy_returns(positions[rule][first], excess[first], COST)) for rule in RULES}
    best = max(scores, key=scores.get)
    print("Yearly Sharpe ratio before the paper, after costs")
    for rule in RULES:
        print(f"  {names[rule]:26}{scores[rule] * year:5.2f}{'   <- best' if rule == best else ''}")

    for title, (start, end), trials in (("Before the paper", BEFORE, len(RULES)), ("After the paper", AFTER, 1)):
        rows = warm & (dates >= start) & (dates <= end)
        position, market = positions[best][rows], excess[rows]
        net = strategy_returns(position, market, COST)
        deflated = deflated_sharpe(net, n_trials=trials)
        placebo = placebo_test(position, market, cost=COST, n_trials=trials, n_placebos=5000)
        ahead = lookahead_check(lambda x: signal(x, *best), prices[dates <= end], start=201)
        same_close = strategy_returns(delay(signal(prices, *best), 1)[rows], market, COST)
        print(f"\n{title}: {dates[rows][0]} to {dates[rows][-1]}, {rows.sum():,} days, rules counted: {trials}")
        print(f"  Best rule, yearly Sharpe ratio     {deflated.sharpe * year:6.2f}")
        print(f"  Stock market, always held          {sharpe(market) * year:6.2f}")
        print(f"  In stocks                          {position.mean():6.0%}  of days, "
              f"{np.abs(np.diff(position)).sum() / len(net) * YEAR:.1f} trades a year")
        print(f"  Deflated Sharpe                    {deflated.probability:6.1%}  {word(deflated.passed)}")
        print(f"  Placebo                        p = {placebo.p_value:.4f}, pass mark {placebo.threshold:.3f}  "
              f"{placebo.verdict.upper()}")
        print(f"  Look-ahead                         {len(ahead.leaks)} of {ahead.checked} rows  {word(ahead.passed)}")
        print(f"  All three                          {word(deflated.passed and placebo.verdict == 'pass' and ahead.passed)}")
        print(f"  (Traded at the signal's own close  {sharpe(same_close) * year:6.2f})")
        # Added after the first run: a copy moved earlier by less than the rule's memory trades on prices from its own
        # future, so it is not a worthless copy. Leave those out, and use every other shift instead of a sample.
        clean = placebo_test(position, market, cost=COST, n_trials=trials, n_placebos=len(position), min_shift=best[1] + 2)
        print(f"  Added later: placebo, clean copies p = {clean.p_value:.4f}  {clean.verdict.upper()}")


if __name__ == "__main__":
    main()
