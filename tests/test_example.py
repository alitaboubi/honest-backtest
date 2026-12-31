import unittest

import numpy as np

from examples.moving_averages import average, delay, parse, signal
from honest_backtest import lookahead_check, placebo_test, strategy_returns

FILE = """Made by hand for this test

,Mkt-RF,SMB,HML,RF
19260701,    0.10,   -0.25,   -0.27,    0.01
19260702,   -0.45,   -0.33,   -0.06,    0.01

Copyright
"""


class MovingAverages(unittest.TestCase):
    def test_reads_the_library_format(self):
        dates, excess, bills = parse(FILE)
        self.assertEqual(dates.tolist(), [19260701, 19260702])
        np.testing.assert_allclose(excess, [0.001, -0.0045])
        np.testing.assert_allclose(bills, [0.0001, 0.0001])

    def test_bad_files_are_refused(self):
        for bad in (FILE.replace("Mkt-RF", "Market"), FILE.replace("-0.45", "-99.99"), FILE.replace("19260702", "19260630"),
                    FILE.replace("192607", "x")):
            with self.assertRaises(ValueError):
                parse(bad)

    def test_average_uses_the_last_days_only(self):
        np.testing.assert_allclose(average(np.array([1.0, 2, 3, 6]), 2), [np.nan, 1.5, 2.5, 4.5])

    def test_signal_needs_the_whole_band(self):
        prices = np.array([100.0, 100, 101, 104])
        self.assertEqual(signal(prices, 1, 2, 0.0).tolist(), [0, 0, 1, 1])
        self.assertEqual(signal(prices, 1, 2, 0.01).tolist(), [0, 0, 0, 1])

    def test_a_signal_earns_nothing_until_the_close_after_it(self):
        # Seen at the close of day 1, bought at the close of day 2, so day 3 is the first day it earns.
        position = delay(np.array([0.0, 1, 1, 1]), 2)
        np.testing.assert_allclose(strategy_returns(position, [0.1, 0.1, 0.1, 0.1]), [0, 0, 0, 0.1])

    def test_signal_does_not_read_the_future(self):
        prices = np.cumprod(1 + np.random.default_rng(0).normal(0, 0.01, 1000))
        self.assertTrue(lookahead_check(lambda x: signal(x, 5, 150, 0.01), prices, start=200).passed)

    def test_copies_moved_earlier_than_the_lookback_have_seen_the_future(self):
        # Even in a market with no pattern, a trend rule moved 20 days earlier looks brilliant.
        returns = np.random.default_rng(3).normal(0, 0.01, 6000)
        position = delay(signal(np.cumprod(1 + returns), 1, 150, 0.0), 1)
        short = placebo_test(position, returns, n_placebos=6000, min_shift=20)
        safe = placebo_test(position, returns, n_placebos=6000, min_shift=151)
        self.assertGreater(short.placebo_sharpes[-1], safe.placebo_sharpes.max())  # last shift = 20 days earlier


if __name__ == "__main__":
    unittest.main()
