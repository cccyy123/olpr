"""Independent policy implementations for the non-degenerate experiment."""
import math
import unittest

import numpy as np
from scipy.optimize import linprog

from olpr.finite import REWARD, USE, air_online, air_plan, air_schedule, dual_online


def lp(demand, stock):
    result = linprog(-REWARD[:3], A_ub=2*USE[:3].T, b_ub=stock,
                     bounds=[(0, value) for value in demand], method="highs")
    assert result.success
    return result.x


def scalar_air(path, times):
    """Literal, unscaled fluid LP with an independent solver."""
    stock = np.zeros(2)
    counts = np.zeros(3)
    quota, demand = np.zeros(3), np.zeros(3)
    total = 0
    for t, j in enumerate(path, 1):
        if t in times:
            remaining = len(path)+1-t
            demand = counts/(t-1)*remaining
            quota = lp(demand, stock+remaining)
        if (quota[j]+1e-9 >= max(1, demand[j]-quota[j])
                and np.all(stock >= 2*USE[j])):
            quota[j] -= 1
            stock -= 2*USE[j]
            total += REWARD[j]
        stock += 1
        counts[j] += 1
        demand[j] -= 1
    return total


def scalar_dual(path):
    stock, prices = np.zeros(2), np.zeros(2)
    scale = math.sqrt(len(path)*math.log(len(path)))
    total = 0
    for t, j in enumerate(path, 1):
        a = 2*USE[j]
        if t > math.ceil(scale):
            propose = REWARD[j] > prices @ a
            if propose and np.all(stock >= a):
                stock -= a
                total += REWARD[j]
            prices = np.maximum(0, prices+(a*propose-1)/scale)
        stock += 1
    return total


class Comparisons(unittest.TestCase):
    def test_unequal_capacity_lp(self):
        rng = np.random.default_rng(88)
        for _ in range(100):
            d = rng.uniform(0, 20, 3)
            c = rng.integers(0, 18, 2)
            np.testing.assert_allclose(air_plan(d, c), lp(d, 2*c), atol=1e-8)

    def test_air_schedule_and_decisions(self):
        times = {3, 5, 9, 22, 79, 256, 434, 491, 504, 508, 510}
        self.assertEqual(air_schedule(512), times)
        orders = np.random.default_rng(22).choice(3, (512, 8), p=[.2,.1,.7])
        orders[:, :3] = np.arange(3)
        np.testing.assert_array_equal(air_online(orders),
                                      [scalar_air(path, times) for path in orders.T])

    def test_dual_tracking_and_stockouts(self):
        orders = np.random.default_rng(9).integers(3, size=(512, 32))
        orders[:, :3] = np.arange(3)
        np.testing.assert_array_equal(dual_online(orders),
                                      [scalar_dual(path) for path in orders.T])
