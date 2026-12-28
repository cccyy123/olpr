import unittest

import numpy as np
from scipy.stats import t

from olpr.archive import select
from olpr.finite import simulate
from olpr.summary import summarize


class StatisticsTests(unittest.TestCase):
    def test_student_bounds(self):
        x = [1., 2., 3., 4., 5.]
        r = summarize(x)
        self.assertEqual(r["mean"], 3)
        self.assertEqual(r["n"], 5)
        np.testing.assert_allclose([r["low"], r["high"]], t.interval(.95, 4, loc=3, scale=np.sqrt(.5)))
        self.assertEqual(summarize([4, 4])["low"], 4)
        for invalid in ([1], [1, np.nan]):
            with self.assertRaises(ValueError):
                summarize(invalid)

    def test_selection(self):
        row = dict(dist_idx=2, C3=5, C4=.3, C5=1.7, Q1=.3, gamma=5, m=5)
        records = [row, dict(row, m=10), dict(row, gamma=.5), dict(row, gamma=1)]
        self.assertEqual(select(records, row, 5), [row])

    def test_replay(self):
        for mode in ("regular", "hard"):
            a = list(simulate([32,64], 100, 327, mode))
            b = list(simulate([64], 100, 327, mode))
            for x,y in zip([r for r in a if r[0]==64],b,strict=True):
                np.testing.assert_array_equal(x[2],y[2])
                np.testing.assert_array_equal(x[3],y[3])
