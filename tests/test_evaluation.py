import unittest
from src.evaluation import wilson_interval


class IntervalTests(unittest.TestCase):
    def test_no_purchases_still_has_uncertainty(self):
        low, high = wilson_interval(0, 100)
        self.assertAlmostEqual(low, 0)
        self.assertAlmostEqual(high, .0369934982, places=7)

    def test_half_purchases_is_symmetric(self):
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low, .4038315304, places=7)
        self.assertAlmostEqual(high, 1-low)

    def test_invalid_counts_fail(self):
        for successes, total in [(0, 0), (-1, 10), (11, 10)]:
            with self.assertRaises(ValueError):
                wilson_interval(successes, total)
