# Methods and reproducibility

## Finite-support instances

We simulate two resources. In the replenishment model both start empty and receive one physical unit per period before the decision. One token equals two physical units. The code indexes the following types from zero.

| Paper type | Consumption | Reward | Section 5.2 | Non-degenerate variant |
| ---|---|---:|---:|---:|
| 1 | (2,2) | 3 | 1/4 | 0.1 |
| 2 | (2,0) | 2 | 1/4 | 0.2 |
| 3 | (0,2) | 2 | 1/4 | 0.7 |
| 4 | (0,0) | 0 | 1/4 | absent |

The configuration field `regular.type_weights` gives the three probabilities in tenths. Only the simulator uses these weights. All paths consist of independent draws. The hard case fixes total supply at $T$ units per resource. In the comparison model the decision maker receives all $T$ units at time zero and no replenishment. A paired trial uses the same order sequence in both models. Each policy is compared with integer hindsight under its own supply schedule. This isolates timing while keeping the total budget, order law, and knowledge of the distribution fixed.

### Exact integer hindsight

The implementation in `olpr/finite.py` uses the following special structure. Let $J(t)$ count joint arrivals, $S_j(t)$ count singleton arrivals for resource $j$, and $B(t)$ equal $\lfloor t/2\rfloor$ for gradual replenishment or $\lfloor T/2\rfloor$ for upfront supply. Counts at $t=0$ are zero. Define

$$
D_j=\max_{0\le t\le T}\{J(t)+S_j(t)-B(t)\},\qquad
L_j=\max_{0\le t\le T}\{S_j(t)-B(t)\}.
$$

Fix the total number $z$ of rejected joint orders. Rejecting the earliest $z$ gives the greatest possible relief at every prefix. The remaining compulsory singleton rejections are exactly

$$
u_j(z)=\max_t \{J(t)+S_j(t)-B(t)-\min(J(t),z)\}
=\max(L_j,D_j-z).
$$

These quotas can be met by rejecting the earliest $u_j(z)$ singletons of each kind whenever $z$ is feasible. A necessary and sufficient condition is $u_j(z)\le S_j(T)$ for both resources. The rejection cost $3z+2u_1(z)+2u_2(z)$ decreases by one per additional joint rejection until $z^*=\min_j(D_j-L_j)$, then increases by at least one. To see feasibility, put $z_0=\max_t(J(t)-B(t))$ and take maximizing times $t$ for $z_0$ and $s$ for $L_j$. If $s\le t$, then $D_j\ge z_0+S_j(t)\ge z_0+L_j$. If $s>t$, then $D_j\ge J(s)+L_j\ge z_0+L_j$. Thus $z_0\le z^*\le J(T)$ and $D_j-z^*\le S_j(T)$. The exact value is

$$
3J(T)+2\sum_j S_j(T)-2\sum_j D_j+z^*.
$$

This expression enforces prefix feasibility, including periods in which there are too few joint orders to meet a rejection quota. It is specific to these three paying types. The tests compare the formula with enumeration of every binary decision vector on every path through six periods under both supply schedules.

### Optimal online decisions in the hard case

At even horizons, let $V_n(i,j)$ be the expected future reward with $n$ orders left and $(i,j)$ tokens available immediately after today's refill. Use $V_0=0$. The next period supplies one token per resource if supply is gradual and $n$ is even, and zero otherwise. Write this vector as $b_n$. For a type $k$ with token demand $a_k$ and reward $r_k$, compute

$$
V_n(x)=\tfrac14\sum_{k=1}^4\max_{y\in\{0,1\},\, y a_k\le x}
\left\{y r_k+V_{n-1}(x-y a_k+b_n)\right\}.
$$

The policy sees the current order and knows the law. It never sees future realizations. Each resource can use at most $n$ tokens over $n$ periods, so stocks above $n$ are equivalent. The tables store only reachable ranges, two rolling value layers, and a decision mask for each state. We simulate these decisions and report the sample mean of the pathwise hindsight gap. The expected online values from Bellman recursion are also saved as an independent diagnostic. Computations use floating point. Dense masks have cubic memory growth, so the full grid ends at $T=2048$.

### Non-degenerate policy comparison

All three policies start empty and see exactly the same 1,000 paths at each horizon. They know the deterministic supply schedule. They do not receive the order probabilities or any future orders. Each checks feasibility before crediting the current unit of supply, as in Algorithms 1 and 2. The integer hindsight benchmark uses the full model, including the current supply. It is shared by all three policies on each path.

**Algorithm 1** (CSV key `dual`) rejects the first $\lceil\sqrt{T\ln T}\rceil$ orders and then updates the price with step $1/\sqrt{T\ln T}$. These practical coefficients preserve the theoretical dependence on the horizon. The unconstrained price proposal drives the projected update even on stockouts. Only feasible acceptances generate reward and use inventory. Prices are stored in multiples of the step size.

**Algorithm 2** (CSV key `batch`) retains the practical parameters and paths from the original finite experiment.

The induced LP for probabilities $(0.1,0.2,0.7)$ has the unique optimum $X=(0.1,0.2,0.4)$. All of the first two types fit on resource 1. On resource 2, a joint order has priority over a singleton. The three positive acceptance variables, one positive rejection variable and one positive resource slack give $m+n=5$ positive variables. The zero-reward dummy type is absent.

The implementation uses one warm-up batch and even batch length $\kappa=2\lceil 3\log_2 T\rceil$. These are practical constants. We retain the pseudocode's pre-refill feasibility check, accept all feasible binding types, and use the previous batch to update budgets. No distribution parameters are passed to the policy. For counts $(a,b,c)$ in a full batch, let $q=\kappa/2$. The plan for joint orders is $x=\min(a,\max(0,q-\min(b,c)))$ and the singleton plans are $\min(b,q-x),\min(c,q-x)$. This solves the empirical LP because a joint order earns more than one singleton and less than two. The policy also handles a partial final batch. Non-monotonicity is possible when batch lengths and the final remainder change with $T$.

**Adapted AIR** (CSV key `air`) follows Algorithm 1 and Sections 2.2 and 4.1 of [Li, Wang and Zhang, Infrequent Resolving Algorithm for Online Linear Programming](https://arxiv.org/pdf/2408.00465). For $a=0.7$ and $K=\lceil\log_{1/a}(\log_3 T)\rceil$, solve at $T/2$, $\lceil T^{a^k}\rceil$ and $\lceil T-T^{a^k}\rceil$ for $1\le k\le K$. These are one-based periods on the even horizon grid. Before the first solve the acceptance quotas are zero.

At a solve in period $t$, forecast $d_i=(T-t+1)N_i(t-1)/(t-1)$ from past counts. The virtual budget for each resource is pre-refill stock plus $T-t+1$. Divide this by two to obtain token budgets $c_1,c_2$. The joint allocation is

$$
u_1=\min\{d_1,c_1,c_2,\max(0,c_1-d_2,c_2-d_3)\}.
$$

Set $u_2=\min(d_2,c_1-u_1)$ and $u_3=\min(d_3,c_2-u_1)$. Each extra joint order earns three and costs two per displaced singleton. It is profitable until both singletons are displaced. Keep a common denominator $t-1$ so that ties are exact. Accept a physically feasible type $i$ if $u_i\ge1$ and $2u_i\ge d_i$. Decrement $d_i$ on every arrival of that type and $u_i$ on acceptance. Recompute the vectors at the next solve. Only the budget and feasibility treatment change for replenishment. The classical AIR guarantee does not automatically extend to this setting.

In `finite_summary.csv`, `air_minus_batch` and `dual_minus_batch` subtract Algorithm 2 regret from the named comparator's regret path by path. Positive values favor Algorithm 2. The hard-instance contrast `paired` is gradual minus upfront regret. The two comparisons have different order laws and cannot identify the effect of degeneracy by comparing levels.

## Continuous archive

The archive filters use the actual fields in each record. Input I selects exp40, distribution 1 and gamma 0. Input II selects exp42, distribution 2 and gamma 5. Both use $C_3=5$, $C_4=0.3$, $C_5=1.7$ and $Q_1=0.3$. The legacy script for Input II lists only 0.5 and 1.0, but the archive also contains 5. The selected gamma matches the paper's inventory filenames and the magnitude of its regret curves. The code passes gamma as the standard deviation to NumPy. The normal model has unbounded support and is an empirical stress test.

The archived benchmark allows fractional acceptance and enforces resource constraints only at the end of the horizon. Its gap to a feasible policy upper bounds true regret. We label the vertical axis “Terminal LP gap”. Because both methods share the same benchmark on a path, subtracting their gaps cancels the benchmark. This gives the difference of rewards exactly. The baseline in the imported code initializes its virtual budget from realized total supply. Physical feasibility is checked before the current refill. The solver archive does not contain status certificates. The audit independently re-solves 12 small LPs with HiGHS.

## Statistical protocol

- All averages use the full reported grid. The original 33 horizons share seed IDs 2000–2099. We match methods within a seed, model, dimension and horizon. No pooling across horizons is used.
- The finite runs use NumPy's default generator with entropy [seed, 0, T] in both timing regimes and [seed, 1, T, block start] for non-degenerate paths, with at most 1,024 paths per block. The master seed is 20261228.
- For a path quantity $Y$ we report $\bar Y\pm t_{0.975,n-1}\,s/\sqrt n$, where $s$ is the sample standard deviation. Differences are formed before averaging. Intervals are approximate and pointwise. They provide no simultaneous coverage claim. For near-zero stockout counts, the untruncated lower endpoint can be negative.
- Inventory panels use individual trajectories from exp43 at $T=50000$. Input I uses seed 2020 and resources 4 and 5 for $m=5,10$. Input II uses seed 2021 and resources 5 and 10. These are one-based labels. No sampling band is attached to a single path.
