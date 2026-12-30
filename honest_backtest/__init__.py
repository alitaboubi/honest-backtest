"""Three checks that catch the common ways a backtest lies."""

from .checks import (
    DeflatedSharpe,
    LookaheadReport,
    PlaceboReport,
    deflated_sharpe,
    expected_best_sharpe,
    lookahead_check,
    placebo_test,
    sharpe,
    strategy_returns,
)

__all__ = [
    "DeflatedSharpe",
    "LookaheadReport",
    "PlaceboReport",
    "deflated_sharpe",
    "expected_best_sharpe",
    "lookahead_check",
    "placebo_test",
    "sharpe",
    "strategy_returns",
]
__version__ = "0.1.0"
