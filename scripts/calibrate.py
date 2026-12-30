"""Measure how often each check is wrong on data where the truth is known. Prints the figures used in the README."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # several processes below; one thread each

import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from honest_backtest import deflated_sharpe, placebo_test, sharpe, strategy_returns

RUNS, DAYS, TRIALS = 2000, 1000, 50


def coin_toss(rng, n):
    flips = np.cumsum(rng.random((n, DAYS)) < 0.1, axis=1) % 2
    return rng.choice([-1.0, 1.0], (n, 1)) * np.where(flips, -1.0, 1.0)


def one(seed):
    rng = np.random.default_rng(seed)
    # Fat tails (Student t, 5 degrees of freedom) and 1 % daily volatility.
    flat = 0.01 * rng.standard_t(5, DAYS) / math.sqrt(5 / 3)
    rising = flat + 0.001
    positions = coin_toss(rng, TRIALS)
    scores = [sharpe(strategy_returns(p, flat)) for p in positions]
    first = strategy_returns(positions[0], flat)
    best = strategy_returns(positions[int(np.argmax(scores))], flat)
    mostly_long = np.where(rng.random(DAYS) < 0.8, 1.0, 0.0)
    informed = np.where(flat + rng.normal(0, 0.10, DAYS) > 0, 1.0, -1.0)
    informed_returns = strategy_returns(informed, flat)

    def placebo(position, market):
        return placebo_test(position, market, n_placebos=199, seed=seed).verdict == "pass"

    return (
        deflated_sharpe(first, 1).passed,
        deflated_sharpe(best, 1).passed,
        deflated_sharpe(best, TRIALS, float(np.std(scores, ddof=1))).passed,
        placebo(positions[0], flat),
        deflated_sharpe(strategy_returns(mostly_long, rising), 1).passed,
        placebo(mostly_long, rising),
        sharpe(informed_returns) * math.sqrt(252),
        placebo(informed, flat),
        deflated_sharpe(informed_returns, 1).passed,
        deflated_sharpe(informed_returns, TRIALS).passed,
    )


NAMES = (
    "worthless, 1 tried: deflated Sharpe passes",
    f"worthless, best of {TRIALS}, the others hidden: passes",
    f"worthless, best of {TRIALS}, all counted: passes",
    "worthless timing: placebo passes",
    "random timing, 80 % long, rising market: Sharpe alone passes",
    "random timing, 80 % long, rising market: placebo passes",
    "informed: mean yearly Sharpe",
    "informed: placebo passes",
    "informed, 1 tried: deflated Sharpe passes",
    f"informed, {TRIALS} tried: deflated Sharpe passes",
)

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = np.array(list(pool.map(one, range(RUNS), chunksize=50)), dtype=float)
    print(f"{RUNS} simulated histories of {DAYS} days")
    for i, name in enumerate(NAMES):
        value = rows[:, i].mean()
        print(f"{name:62s} {value:6.2f}" if i == 6 else f"{name:62s} {value:6.1%}")
