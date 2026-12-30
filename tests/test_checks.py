import math
import unittest

import numpy as np

from honest_backtest import (
    deflated_sharpe,
    expected_best_sharpe,
    lookahead_check,
    placebo_test,
    sharpe,
    strategy_returns,
)
from honest_backtest.__main__ import random_strategies


def rng(seed=0):
    return np.random.default_rng(seed)


class Returns(unittest.TestCase):
    def test_costs_are_charged_on_entry_and_on_every_change(self):
        net = strategy_returns([1, 1, -1], [0.0, 0.0, 0.0], cost=0.01)
        np.testing.assert_allclose(net, [-0.01, 0.0, -0.02])

    def test_position_earns_the_return_of_its_own_row(self):
        np.testing.assert_allclose(strategy_returns([0, 1, -1], [0.5, 0.1, 0.2]), [0, 0.1, -0.2])

    def test_bad_input_is_refused(self):
        for call in (
            lambda: strategy_returns([1, 2], [1.0]),
            lambda: strategy_returns([1, 1], [0.1, float("nan")]),
            lambda: strategy_returns([1, 1], [0.1, 0.1], cost=-1),
            lambda: strategy_returns([[1]], [[1]]),
            lambda: sharpe([0.01, 0.01, 0.01, 0.01]),
            lambda: sharpe([1.0, 2.0]),
        ):
            with self.assertRaises(ValueError):
                call()


class Deflated(unittest.TestCase):
    def test_luck_bar_matches_simulation(self):
        best = rng().normal(size=(20000, 100)).max(axis=1).mean()
        self.assertAlmostEqual(expected_best_sharpe(100, 1.0), best, delta=0.04)

    def test_one_trial_has_no_luck_bar(self):
        self.assertEqual(expected_best_sharpe(1, 1.0), 0.0)

    def test_matches_the_formula_by_hand_for_symmetric_returns(self):
        # Two values, equally often: skew 0, kurtosis 1, so the spread is exactly 1.
        r = np.array([0.03, -0.01] * 50)
        sr = 0.01 / (0.02 * math.sqrt(100 / 99))
        expected = 0.5 * math.erfc(-sr * math.sqrt(99) / math.sqrt(2))
        self.assertAlmostEqual(deflated_sharpe(r, 1).probability, expected, places=12)

    def test_more_trials_never_help(self):
        r = rng(1).normal(0.001, 0.01, 1000)
        probabilities = [deflated_sharpe(r, n).probability for n in (1, 2, 10, 100, 1000)]
        self.assertEqual(probabilities, sorted(probabilities, reverse=True))

    def test_best_of_many_random_strategies_passes_only_if_the_others_are_hidden(self):
        market, positions = random_strategies(7)
        best = max((strategy_returns(p, market) for p in positions), key=sharpe)
        self.assertTrue(deflated_sharpe(best, 1).passed)
        self.assertFalse(deflated_sharpe(best, len(positions)).passed)

    def test_matches_the_formula_by_hand_for_skewed_returns(self):
        # 1 in 5 periods wins 4, the rest lose 0.5: mean 0.4, variance 3.24, skew 1.5, kurtosis 3.25.
        r = np.array([4, -0.5, -0.5, -0.5, -0.5] * 20)
        sr = 0.4 / math.sqrt(3.24 * 100 / 99)
        z = sr * math.sqrt(99) / math.sqrt(1 - 1.5 * sr + 2.25 / 4 * sr**2)
        self.assertAlmostEqual(deflated_sharpe(r, 1).probability, 0.5 * math.erfc(-z / math.sqrt(2)), places=12)

    def test_strong_edge_survives_many_trials(self):
        self.assertTrue(deflated_sharpe(rng(2).normal(0.002, 0.01, 2000), 1000).passed)

    def test_zero_trials_is_refused(self):
        with self.assertRaises(ValueError):
            deflated_sharpe(rng().normal(size=50), 0)


class Placebo(unittest.TestCase):
    def setUp(self):
        self.returns = rng(3).normal(0, 0.01, 1500)

    def test_real_timing_passes(self):
        informed = np.where(self.returns + rng(4).normal(0, 0.03, 1500) > 0, 1.0, -1.0)
        self.assertEqual(placebo_test(informed, self.returns).verdict, "pass")

    def test_holding_a_rising_market_is_not_timing(self):
        rising = self.returns + 0.002
        self.assertGreater(sharpe(rising), 0.15)
        self.assertEqual(placebo_test(np.ones(1500), rising).verdict, "fail")

    def test_too_few_placebos_is_inconclusive_not_a_verdict(self):
        report = placebo_test(np.sign(self.returns), self.returns, n_trials=1000)
        self.assertEqual(report.verdict, "inconclusive")

    def test_same_seed_same_answer(self):
        p = np.sign(rng(5).normal(size=1500))
        a, b = (placebo_test(p, self.returns, n_placebos=100, seed=9) for _ in range(2))
        np.testing.assert_array_equal(a.placebo_sharpes, b.placebo_sharpes)

    def test_short_series_is_refused(self):
        with self.assertRaises(ValueError):
            placebo_test(np.ones(30), rng().normal(size=30), min_shift=20)


class Lookahead(unittest.TestCase):
    def setUp(self):
        self.x = np.cumsum(rng(6).normal(size=600))

    @staticmethod
    def trailing_mean(x):
        return np.array([x[max(0, t - 9) : t + 1].mean() for t in range(len(x))])

    def test_honest_signal_passes(self):
        self.assertTrue(lookahead_check(self.trailing_mean, self.x).passed)

    def test_known_leaks_are_found(self):
        leaks = {
            "full-sample scaling": lambda x: (x - x.mean()) / x.std(),
            "tomorrow's value": lambda x: np.append(x[1:], x[-1]),
            "centred window": lambda x: np.convolve(x, np.ones(5) / 5, mode="same"),
        }
        for name, signal in leaks.items():
            with self.subTest(name):
                self.assertFalse(lookahead_check(signal, self.x).passed)

    def test_missing_values_during_warm_up_are_not_leaks(self):
        def warm_up(x):
            out = self.trailing_mean(x)
            out[:200] = np.nan
            return out

        self.assertTrue(lookahead_check(warm_up, self.x, start=100).passed)

    def test_signal_that_edits_its_input_cannot_hide_a_leak(self):
        def edits(x):
            x -= x.mean()
            return x

        self.assertFalse(lookahead_check(edits, self.x).passed)

    def test_the_data_of_the_caller_is_never_changed(self):
        before = self.x.copy()

        def edits(x):
            x -= x.mean()
            return x

        lookahead_check(edits, self.x)
        np.testing.assert_array_equal(self.x, before)

    def test_last_row_is_not_counted_because_it_has_no_future(self):
        report = lookahead_check(self.trailing_mean, self.x, start=len(self.x) - 2, n_points=5)
        self.assertEqual(report.checked, 1)

    def test_wrong_length_is_refused(self):
        with self.assertRaises(ValueError):
            lookahead_check(lambda x: x[1:], self.x)


if __name__ == "__main__":
    unittest.main()
