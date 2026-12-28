"""Tiny independent oracles catch indexing, clipping and timing mistakes."""
import itertools
import unittest
from functools import lru_cache

import numpy as np

from olpr.finite import (REWARD, USE, batch_online, batch_plan, bellman,
                         hindsight, optimal_online)


def exhaustive(orders, upfront):
    """Enumerate all accept/reject vectors. Supply arrives before decision."""
    T, runs = orders.shape
    answer = np.zeros(runs)
    supply = T if upfront else np.arange(1, T + 1)[:, None, None]
    for actions in itertools.product([0, 1], repeat=T):
        take = np.array(actions)[:, None]
        used = np.cumsum(2 * USE[orders] * take[:, :, None], axis=0)
        feasible = (used <= supply).all(axis=(0, 2))
        reward = np.sum(REWARD[orders] * take, axis=0)
        answer = np.maximum(answer, reward * feasible)
    return answer


def reference_dp(T, upfront):
    """Bellman recursion in physical inventory units, without state compression."""
    @lru_cache(None)
    def value(t, first, second):
        if t == T:
            return 0.
        i, j = first + int(not upfront), second + int(not upfront)
        reject = value(t+1, i, j)
        total = 0.
        for reward, (a, b) in zip(REWARD, USE):
            take = -np.inf
            if i >= 2*a and j >= 2*b:
                take = reward + value(t+1, i-2*a, j-2*b)
            total += max(take, reject)
        return total / 4
    return value(0, T if upfront else 0, T if upfront else 0)


class FiniteTests(unittest.TestCase):
    def test_all_paths(self):
        for T in range(1, 7):
            x = np.array(list(itertools.product(range(4), repeat=T))).T
            for upfront in (False, True):
                opt = exhaustive(x, upfront)
                np.testing.assert_array_equal(hindsight(x, upfront), opt)
                if T % 2 == 0:
                    masks, values = bellman(8, upfront)
                    achieved = optimal_online(x, masks, upfront)
                    self.assertTrue((achieved <= opt).all())
                    self.assertAlmostEqual(achieved.mean(), values[T])
                    self.assertAlmostEqual(values[T], reference_dp(T, upfront))

    def test_full_horizon_policy(self):
        for upfront in (False, True):
            _, values = bellman(32, upfront)
            for T in (8, 16, 32):
                self.assertAlmostEqual(values[T], reference_dp(T, upfront))

    def test_batch_lp(self):
        # Enumerate feasible vertices in half-order units, including odd lengths.
        for length in range(1, 10):
            for a in range(length+1):
                for b in range(length-a+1):
                    counts = np.array([a, b, length-a-b])
                    plan = batch_plan(counts, length)
                    self.assertTrue((plan <= counts).all() and (plan >= 0).all())
                    self.assertTrue((2*plan @ USE[:3] <= length).all())
                    candidates = itertools.product(*(range(2*k+1) for k in counts))
                    opt = max(3*i+2*(j+k) for i,j,k in candidates
                              if i+j <= length and i+k <= length)
                    self.assertEqual(2*(plan @ REWARD[:3]), opt)

    def test_batch_policy(self):
        x = np.array(list(itertools.product(range(3), repeat=7))).T
        got = batch_online(x, length=2)
        self.assertTrue((got <= exhaustive(x, False)).all())
        # First batch 1,2 fills both budgets. In the next batch both
        # singletons bind and the common type was absent in the sample.
        self.assertEqual(batch_online(np.array([[1], [2], [1], [2]]), length=2)[0], 4)
        self.assertTrue((batch_online(x, length=8) == 0).all())

    def test_horizon_input(self):
        with self.assertRaises(ValueError):
            bellman(5)
