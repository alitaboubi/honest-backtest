"""The checks. Sharpe ratios here are per period; multiply by sqrt(periods per year) to annualise.

Timing convention, used everywhere: ``position[t]`` is decided with data up to the end of period ``t - 1`` and
earns ``returns[t]``. If your position uses the close of ``t``, shift it by one before you call anything here.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

_NORMAL = NormalDist()
_EULER_GAMMA = 0.5772156649015329


def _series(values, name: str) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} contains NaN or infinite values; decide what they mean before testing")
    return a


def strategy_returns(position, returns, cost: float = 0.0) -> np.ndarray:
    """Net return per period: position times return, minus ``cost`` per unit of position traded.

    The entry from flat into ``position[0]`` is charged too.
    """
    p, r = _series(position, "position"), _series(returns, "returns")
    if len(p) != len(r):
        raise ValueError("position and returns must have the same length")
    if cost < 0:
        raise ValueError("cost must not be negative")
    return p * r - cost * np.abs(np.diff(p, prepend=0.0))


def sharpe(returns) -> float:
    """Mean over standard deviation, per period."""
    r = _series(returns, "returns")
    if len(r) < 3:
        raise ValueError("need at least 3 returns")
    sd = r.std(ddof=1)
    if sd <= 1e-12 * max(1.0, float(np.abs(r).max())):
        raise ValueError("returns do not vary, so the Sharpe ratio is undefined")
    return float(r.mean() / sd)


# --- 1. How many things did you try? -------------------------------------------------------------------------


def expected_best_sharpe(n_trials: int, sharpe_std: float) -> float:
    """The Sharpe ratio that the best of ``n_trials`` worthless, independent strategies reaches on average."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1: the strategy you are testing counts")
    if n_trials == 1:
        return 0.0
    a = _NORMAL.inv_cdf(1 - 1 / n_trials)
    b = _NORMAL.inv_cdf(1 - 1 / (n_trials * math.e))
    return sharpe_std * ((1 - _EULER_GAMMA) * a + _EULER_GAMMA * b)


@dataclass(frozen=True)
class DeflatedSharpe:
    sharpe: float
    luck_bar: float
    probability: float
    n_trials: int
    passed: bool


def deflated_sharpe(returns, n_trials: int, sharpe_std: float | None = None, confidence: float = 0.95) -> DeflatedSharpe:
    """Deflated Sharpe ratio (Bailey and Lopez de Prado, 2014).

    ``probability`` is the confidence that the true Sharpe ratio is above ``luck_bar``, the score that luck alone
    gives to the best of ``n_trials``. It accounts for sample length, skew and fat tails.

    ``n_trials`` is every variant you looked at, including the ones you threw away. ``sharpe_std`` is the standard
    deviation of the Sharpe ratios of those trials; without it, the value expected from worthless strategies is used.
    """
    r = _series(returns, "returns")
    sr, n = sharpe(r), len(r)
    if sharpe_std is None:
        sharpe_std = 1 / math.sqrt(n - 1)
    if sharpe_std < 0:
        raise ValueError("sharpe_std must not be negative")
    z = (r - r.mean()) / r.std()
    skew, kurt = float((z**3).mean()), float((z**4).mean())
    bar = expected_best_sharpe(n_trials, sharpe_std)
    spread = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    prob = _NORMAL.cdf((sr - bar) * math.sqrt(n - 1) / spread)
    return DeflatedSharpe(sr, bar, prob, n_trials, prob >= confidence)


# --- 2. Does the timing matter? ------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaceboReport:
    sharpe: float
    placebo_sharpes: np.ndarray
    p_value: float
    threshold: float
    verdict: str  # "pass", "fail" or "inconclusive"


def placebo_test(
    position,
    returns,
    *,
    cost: float = 0.0,
    n_trials: int = 1,
    alpha: float = 0.05,
    n_placebos: int = 1000,
    min_shift: int = 20,
    seed: int = 0,
) -> PlaceboReport:
    """Compare the strategy with copies of itself moved to the wrong moment.

    Each placebo is the same position series, rotated in time by a random amount. It holds as long and trades (almost)
    as often as the real one, but its link with the market is broken. A strategy whose timing carries information beats
    nearly all of them; one that just holds a rising market does not.

    The pass mark is ``alpha / n_trials``. When there are too few placebos to reach that mark at all, the verdict is
    "inconclusive" instead of "fail".

    Set ``min_shift`` above the number of periods your signal looks back. A copy moved earlier by less than that trades
    on prices from its own future, so it can beat an honest strategy and make it fail.
    """
    p, r = _series(position, "position"), _series(returns, "returns")
    real = sharpe(strategy_returns(p, r, cost))
    if n_trials < 1 or n_placebos < 1 or min_shift < 1:
        raise ValueError("n_trials, n_placebos and min_shift must be at least 1")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    shifts = np.arange(min_shift, len(p) - min_shift + 1)
    if len(shifts) == 0:
        raise ValueError("the series is too short for this min_shift")
    if len(shifts) > n_placebos:
        shifts = np.random.default_rng(seed).choice(shifts, n_placebos, replace=False)
    fakes = np.array([sharpe(strategy_returns(np.roll(p, int(s)), r, cost)) for s in shifts])
    # A constant position gives placebos equal to the real one up to rounding: count those as ties, never as wins.
    p_value = float((1 + (fakes >= real - 1e-12).sum()) / (1 + len(fakes)))
    threshold = alpha / n_trials
    if 1 / (1 + len(fakes)) > threshold:
        verdict = "inconclusive"
    else:
        verdict = "pass" if p_value <= threshold else "fail"
    return PlaceboReport(real, fakes, p_value, threshold, verdict)


# --- 3. Does it read the future? -----------------------------------------------------------------------------


@dataclass(frozen=True)
class LookaheadReport:
    checked: int
    leaks: tuple[int, ...]

    @property
    def passed(self) -> bool:
        return not self.leaks


def lookahead_check(
    make_signal: Callable[[np.ndarray], Sequence[float]],
    data,
    *,
    start: int = 100,
    n_points: int = 50,
    tolerance: float = 1e-9,
) -> LookaheadReport:
    """Recompute the signal with the future removed and see whether the past changes.

    ``make_signal`` takes the data (first axis is time) and returns one value per row. At each checked row ``t`` it is
    run again on ``data[: t + 1]``. If the value at ``t`` is different, it had used rows after ``t``.

    This finds leaks inside the signal function: full-sample scaling, centred windows, negative shifts. It cannot see
    a leak that is already in the data, nor a position traded on the same bar that produced it.
    """
    x = np.asarray(data, dtype=float)
    if not 0 <= start < len(x) - 1:
        raise ValueError("start must leave at least one row after it")
    if n_points < 1:
        raise ValueError("n_points must be at least 1")
    full = np.asarray(make_signal(x.copy()), dtype=float)
    if full.shape != (len(x),):
        raise ValueError("make_signal must return one value per row")
    # The last row has no future to remove, so it is never a useful check.
    points = np.unique(np.linspace(start, len(x) - 2, n_points).astype(int))
    leaks = []
    for t in points:
        cut = np.asarray(make_signal(x[: t + 1].copy()), dtype=float)
        if cut.shape != (t + 1,):
            raise ValueError("make_signal must return one value per row")
        if not np.isclose(cut[-1], full[t], rtol=tolerance, atol=tolerance, equal_nan=True):
            leaks.append(int(t))
    return LookaheadReport(len(points), tuple(leaks))
