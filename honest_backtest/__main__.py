"""python -m honest_backtest: 200 strategies made of pure chance, and what the checks say about the best one."""

import argparse
import math

import numpy as np

from .checks import deflated_sharpe, lookahead_check, placebo_test, sharpe, strategy_returns

DAYS, STRATEGIES, YEAR = 1000, 200, 252


def random_strategies(seed: int, strategies: int = STRATEGIES, days: int = DAYS):
    """A market with no pattern at all, and strategies that go long or short by coin toss, about every 10 days."""
    rng = np.random.default_rng(seed)
    market = rng.normal(0, 0.01, days)
    flips = rng.random((strategies, days)) < 0.1
    first = rng.choice([-1.0, 1.0], (strategies, 1))
    return market, first * np.where(np.cumsum(flips, axis=1) % 2, -1.0, 1.0)


def main() -> None:
    parser = argparse.ArgumentParser(prog="honest_backtest", description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    seed = parser.parse_args().seed
    market, positions = random_strategies(seed)
    scores = [sharpe(strategy_returns(p, market)) for p in positions]
    best = positions[int(np.argmax(scores))]
    returns = strategy_returns(best, market)
    year = math.sqrt(YEAR)

    print(f"{STRATEGIES} coin-toss strategies on {DAYS} days of a market with no pattern.\n")
    naive = deflated_sharpe(returns, n_trials=1)
    print(f"Best one, yearly Sharpe ratio       {naive.sharpe * year:5.2f}")
    print(f"Confidence if you hide the others   {naive.probability:6.1%}  {'PASS' if naive.passed else 'FAIL'}")
    fair = deflated_sharpe(returns, n_trials=STRATEGIES, sharpe_std=float(np.std(scores, ddof=1)))
    print(f"\nWhat luck alone gives the best      {fair.luck_bar * year:5.2f}")
    print(f"Confidence with all {STRATEGIES} counted     {fair.probability:6.1%}  {'PASS' if fair.passed else 'FAIL'}")
    # A pass mark of 0.05 / 200 needs at least 4,000 different time shifts, more than 1,000 days can give.
    placebo = placebo_test(best, market, n_trials=STRATEGIES)
    print(f"Placebo test                        p = {placebo.p_value:.4f}, pass mark {placebo.threshold:.5f}  "
          f"{placebo.verdict.upper()}")

    prices = np.cumsum(market)
    leaky = lookahead_check(lambda x: (x - x.mean()) / x.std(), prices)
    print(f"\nA signal scaled with the full-sample mean: {len(leaky.leaks)} of {leaky.checked} rows used the future  "
          f"{'PASS' if leaky.passed else 'FAIL'}")


if __name__ == "__main__":
    main()
