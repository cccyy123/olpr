"""Finite-support models. Rows index time, columns independent paths.

Types 0, 1, 2, 3 are types 1, 2, 3, 4 in the paper. One token is
two physical units. Replenishment precedes the current order.
"""

import math

import numpy as np

REWARD = np.array([3, 2, 2, 0])
USE = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
DEFAULT_WEIGHTS = (1, 2, 7)


def hindsight(orders, upfront=False):
    """Exact integer optimum for both scenarios, see docs/methods.md.

    D is the largest cumulative deficit. L is the deficit from singletons
    alone, even if every joint order is rejected. Rejecting the earliest
    z joint orders leaves max(L, D-z) compulsory singleton rejections.
    """
    T, n = orders.shape
    d = np.zeros((2, n), dtype=int)
    lower = np.zeros_like(d)
    singles = np.zeros_like(d)
    joint = np.zeros(n, dtype=int)
    for start in range(0, T, 512):
        x = orders[start:start + 512]
        capacity = T // 2 if upfront else (np.arange(len(x))[:, None] + start + 1) // 2
        common = joint + np.cumsum(x == 0, axis=0)
        for j in range(2):
            counts = singles[j] + np.cumsum(x == j+1, axis=0)
            excess = counts - capacity
            lower[j] = np.maximum(lower[j], excess.max(axis=0))
            d[j] = np.maximum(d[j], (common + excess).max(axis=0))
            singles[j] = counts[-1]
        joint = common[-1].copy()
    z = (d - lower).min(axis=0)
    return 3 * joint + 2 * singles.sum(axis=0) - 2 * d.sum(axis=0) + z


def bellman(max_T, upfront=False):
    """Optimal policy for equiprobable orders, for all even T <= max_T.

    With n orders left, i,j tokens are available *after* replenishment.
    The next arrival adds one token iff the next period is even. Store
    a 3-bit decision mask per reachable state and two rolling value layers.
    """
    if max_T < 2 or max_T % 2:
        raise ValueError("Bellman horizons must be positive and even")
    masks = [None]
    values = {}
    prev = np.zeros((1, 1))
    for n in range(1, max_T + 1):
        limit = min(n, max_T // 2 if upfront else (max_T - n + 1) // 2)
        refill = int(not upfront and n % 2 == 0)
        coords = np.minimum(np.arange(limit + 1) + refill, len(prev) - 1)
        skip = prev[np.ix_(coords, coords)]
        value = skip.copy()
        mask = np.zeros_like(skip, dtype=np.uint8)
        for typ, (x, y) in enumerate(USE[:3]):
            # Accept only where today's tokens suffice. Both actions then
            # receive the same refill and face the same continuation problem.
            gain = REWARD[typ] + skip[:limit+1-x, :limit+1-y] - skip[x:, y:]
            mask[x:, y:] |= (gain > 0).astype(np.uint8) << typ
            value[x:, y:] += 0.25 * np.maximum(0, gain)
        masks.append(mask)
        if n % 2 == 0:
            i = n // 2 if upfront else 0
            values[n] = float(value[i, i])
        prev = value
    return masks, values


def optimal_online(orders, masks, upfront=False):
    """Replay one distribution-aware Bellman policy on each path."""
    T, paths = orders.shape
    if T % 2 or T >= len(masks):
        raise ValueError("Use an even horizon covered by the policy")
    tokens = np.full((paths, 2), T // 2 if upfront else 0)
    reward = np.zeros(paths, dtype=int)
    for t, typ in enumerate(orders, 1):
        if not upfront and t % 2 == 0:
            tokens += 1
        n = T + 1 - t
        i, j = np.minimum(tokens, n).T
        take = ((masks[n][i, j] >> typ) & 1).astype(bool)
        tokens -= USE[typ] * take[:, None]
        reward += REWARD[typ] * take
        if tokens.min() < 0:
            raise AssertionError("Bellman policy violated a prefix constraint")
    return reward


def batch_plan(counts, length):
    """Solve Algorithm 2's empirical LP in closed form, in order counts."""
    joint, first, second = counts
    capacity = length / 2
    # A common order earns 3. It beats one singleton (2), but not two (4).
    both = np.clip(capacity - np.minimum(first, second), 0, joint)
    remaining = capacity - both
    return np.array([both, np.minimum(first, remaining), np.minimum(second, remaining)])


def batch_online(orders, length=None, warmup=1):
    """Algorithm 2 with practical constants, using the paper's pre-refill check."""
    T, paths = orders.shape
    if length is None:
        length = 2 * math.ceil(3 * math.log2(T))
    if length < 1 or warmup < 1:
        raise ValueError("Batch length and number of warm-up batches must be positive")
    start = min(T, warmup * length)
    inventory = np.full((paths, 2), start)
    budget = np.zeros((3, paths))
    reward = np.zeros(paths, dtype=int)
    k = np.arange(paths)
    for left in range(start, T, length):
        previous = orders[left-length:left]
        counts = np.array([(previous == i).sum(axis=0) for i in range(3)])
        plan = batch_plan(counts, length)
        always = plan == counts
        budget += plan
        for typ in orders[left:left+length]:
            binding = always[typ, k]
            demand = 2 * USE[typ]
            feasible = (inventory >= demand).all(axis=1)
            take = (binding | (budget[typ, k] >= 1)) & feasible
            budget[typ, k] -= take & ~binding
            inventory += 1 - demand * take[:, None]
            reward += REWARD[typ] * take
    return reward


def dual_online(orders):
    """Algorithm 1 with unit warm-up and step-size coefficients.

    The price recursion uses unconstrained proposals, even after a stockout.
    Represent prices in multiples of the step to prevent drift from rounding.
    """
    T, paths = orders.shape
    scale = math.sqrt(T * math.log(T))
    start = math.ceil(scale)
    stock = np.full((2, paths), start, dtype=np.int64)
    price = np.zeros_like(stock)
    reward = np.zeros(paths, dtype=np.int64)
    for typ in orders[start:]:
        a, b = typ != 2, typ != 1
        propose = (2 + (typ == 0)) * scale > 2 * (price[0]*a + price[1]*b)
        take = propose & (~a | (stock[0] >= 2)) & (~b | (stock[1] >= 2))
        price[0] += 2*(a & propose) - 1
        price[1] += 2*(b & propose) - 1
        np.maximum(price, 0, out=price)
        stock[0] += 1 - 2*(a & take)
        stock[1] += 1 - 2*(b & take)
        reward += (2 + (typ == 0))*take
    return reward


def air_schedule(T):
    """One-based AIR schedule, Li, Wang & Zhang (2024), §§2.2 and 4.1."""
    if T < 4 or T % 2:
        raise ValueError("Use even regular horizons >= 4")
    alpha = 0.7  # alpha = beta in the original numerical experiments
    levels = math.ceil(math.log(math.log(T, 3), 1 / alpha))
    times = {T // 2}
    for k in range(1, levels + 1):
        power = T ** (alpha ** k)
        times.update((math.ceil(power), math.ceil(T - power)))
    return times


def air_plan(demand, capacity):
    """Three-type fluid LP, with unequal capacities in two-unit tokens."""
    joint, first, second = demand
    a, b = capacity
    # The marginal gain from a joint acceptance is 3 minus 2 per
    # displaced singleton. Stop when both singleton types are displaced.
    x = np.minimum(np.minimum(a, b), np.clip(np.maximum(a-first, b-second), 0, joint))
    return np.array([x, np.minimum(first, a-x), np.minimum(second, b-x)])


def air_online(orders):
    """Adapt AIR to unit replenishments, checking pre-refill feasibility.

    Keep quotas and demand in units of 1/(t-1) after a solve at t.
    Even horizons imply integral remaining token budgets, so all argmax
    tests (including ties) are exact.
    """
    T, paths = orders.shape
    times = air_schedule(T)
    stock = np.zeros((2, paths), dtype=np.int64)
    seen = np.zeros((3, paths), dtype=np.int64)
    quota, demand = np.zeros_like(seen), np.zeros_like(seen)
    unit = 1
    reward = np.zeros(paths, dtype=np.int64)
    cols = np.arange(paths)
    for t, typ in enumerate(orders, 1):
        if t in times:
            left, unit = T-t+1, t-1
            demand = seen * left
            quota = air_plan(demand, ((stock + left)//2)*unit)
        a, b = typ != 2, typ != 1
        u = quota[typ, cols]
        take = ((u >= unit) & (2*u >= demand[typ, cols])
                & (~a | (stock[0] >= 2)) & (~b | (stock[1] >= 2)))
        seen[typ, cols] += 1
        demand[typ, cols] -= unit
        quota[typ, cols] -= unit*take
        stock[0] += 1 - 2*(a & take)
        stock[1] += 1 - 2*(b & take)
        reward += (2 + (typ == 0))*take
    return reward


def simulate(horizons, paths, seed, mode, type_weights=DEFAULT_WEIGHTS):
    """Yield independent paths at each T, paired across timing regimes."""
    horizons = sorted(horizons)
    if mode not in ("hard", "regular"):
        raise ValueError(mode)
    if mode == "hard":
        if max(horizons) > 2048:
            raise ValueError("Dense Bellman tables are capped at 2048 for memory")
        for upfront in (False, True):
            masks, expected = bellman(max(horizons), upfront)
            for T in horizons:
                rng = np.random.default_rng([seed, 0, T])
                orders = rng.integers(4, size=(T, paths), dtype=np.uint8)
                best = hindsight(orders, upfront)
                online = optimal_online(orders, masks, upfront)
                yield T, "upfront" if upfront else "gradual", best, online, expected[T]
            del masks
    else:
        if len(type_weights) != 3 or any(type(w) is not int or w <= 0 for w in type_weights) or sum(type_weights) != 10:
            raise ValueError("Expected three positive integer weights summing to ten")
        regular_types = np.repeat(np.arange(3, dtype=np.uint8), type_weights)
        # Separate batches of paths control peak memory without changing
        # the random stream for any given trial.
        for T in horizons:
            best = []
            policies = {"batch": batch_online, "dual": dual_online, "air": air_online}
            online = {name: [] for name in policies}
            for start in range(0, paths, 1024):
                rng = np.random.default_rng([seed, 1, T, start])
                n = min(1024, paths - start)
                orders = rng.integers(10, size=(T, n), dtype=np.uint8)
                orders = regular_types[orders]
                best.append(hindsight(orders))
                for name, policy in policies.items():
                    online[name].append(policy(orders))
            optimum = np.concatenate(best)
            for name, values in online.items():
                yield T, name, optimum, np.concatenate(values), None
