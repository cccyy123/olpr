# Results and manuscript notes

The revision outputs live under [outputs/review](../outputs/review/). Read [methods.md](methods.md) for the two order laws, the exact hindsight calculation, timing and confidence intervals. All intervals below are pointwise 95% Student intervals. Data source for the continuous study is commit `abb3d7a` of the experiment repository.

## R1.3.5(a) — Finite-support evidence

[Figure](../outputs/review/figures/finite_support.pdf) · [Summary CSV](../outputs/review/data/finite_summary.csv)

On the Section 5.2 instance, the only difference between the two treatments is when supply becomes available. The comparison uses 10,000 paired order paths per horizon. Both policies know the law. Hindsight is the feasible integer optimum under the corresponding timing regime.

| T | With replenishment | Without replenishment | Paired regret difference |
|---:|---:|---:|---:|
| 32 | 0.947 | 0.490 | 0.457 [0.436, 0.478] |
| 128 | 1.903 | 0.664 | 1.240 [1.208, 1.272] |
| 512 | 3.508 | 0.794 | 2.714 [2.666, 2.762] |
| 2,048 | 6.244 | 0.840 | 5.404 [5.328, 5.480] |

At the longest horizon, mean regret is 6.244 [6.168, 6.320] with replenishment and 0.840 [0.816, 0.863] without replenishment. This illustrates the cost of gradual replenishment even with optimal decisions given the distribution. The tested grid is below the explicit large-horizon threshold of Theorem 3. It cannot establish the asymptotic exponent.

### Non-degenerate instance

[Timing figure](../outputs/review/figures/finite_degenerate.pdf) · [Policy figure](../outputs/review/figures/finite_nondegenerate.pdf) · [Pathwise data](../outputs/review/data/regular.csv)

The separate non-degenerate instance assigns probabilities (0.1, 0.2, 0.7) to the three paying types. Algorithms 1 and 2 use practical constants. Adapted [AIR](https://arxiv.org/pdf/2408.00465) uses the empirical type mix and plans with current stock plus all remaining deterministic supply. All policies check physical inventory before the current refill. The same 1,000 paths and the same integer hindsight reward are used for each policy at a given horizon.

| T | Algorithm 1 | Algorithm 2 | Adapted AIR | Algorithm 1 minus 2, paired 95% CI | AIR minus 2, paired 95% CI |
|---:|---:|---:|---:|---:|---:|
| 512 | 32.19 | 64.69 | 24.64 | −32.50 [−32.95, −32.05] | −40.06 [−40.78, −39.34] |
| 2,048 | 67.47 | 96.73 | 70.82 | −29.26 [−29.84, −28.67] | −25.91 [−26.86, −24.96] |
| 4,096 | 97.86 | 101.20 | 132.57 | −3.33 [−4.03, −2.64] | 31.37 [30.13, 32.61] |
| 8,192 | 141.58 | 114.18 | 254.44 | 27.41 [26.60, 28.22] | 140.27 [138.82, 141.71] |
| 262,144 | 912.55 | 143.53 | 8,998.91 | 769.01 [766.89, 771.14] | 8,855.38 [8,843.40, 8,867.36] |

Adapted AIR has the lowest mean regret at 512 and 1,024, Algorithm 1 at 2,048 and 4,096, and Algorithm 2 at the six larger horizons. These comparisons are descriptive. The instance was selected after examining both arrival mixes. With the first two probabilities interchanged, adapted AIR had the lowest mean regret at all ten horizons (19.90 versus 127.24 for Algorithm 2 at 262,144). To replay that comparison, set `regular.type_weights` to `[2, 1, 7]` in a copy of the paper configuration and use a separate output directory.

Both finite figures show pointwise 95% intervals and give the numerical intervals at the largest horizon. The non-degenerate plot uses log scales on both axes. The timing experiment uses a linear regret axis. Compare schedules within the first figure and policies within the second.

## R1.3.5(c) — Uncertainty in the continuous experiments

[Five resources](../outputs/review/figures/continuous_m5.pdf) · [Ten resources](../outputs/review/figures/continuous_m10.pdf) · [Paired contrasts](../outputs/review/figures/continuous_paired.pdf) · [Summary CSV](../outputs/review/data/continuous_summary.csv)

The archive contains 13,200 matched records for the selected inputs. Each plotted mean uses 100 trials. The table reports terminal LP gaps and the paired reward gain of the two-stage policy over the adapted baseline at T = 100,000. A positive gain favors the two-stage policy.

| Input | m | Baseline gap | Two-stage gap | Paired reward gain |
|---|---:|---:|---:|---:|
| I | 5 | 1,316.41 | 718.56 | 597.85 [516.30, 679.40] |
| I | 10 | 1,751.00 | 1,116.39 | 634.61 [550.75, 718.46] |
| II | 5 | 2,740.97 | 1,339.54 | 1,401.43 [1,288.91, 1,513.96] |
| II | 10 | 4,169.38 | 2,506.06 | 1,663.31 [1,561.19, 1,765.43] |

The paired intervals are above zero at all 96 settings with T at least 2,000. Among the 36 shorter settings, 19 intervals fall below zero, 6 lie above zero, and 11 include zero. The split at 1,000 and 2,000 is descriptive. The grid has no intervening observations. Inference is pointwise with no familywise coverage claim. For example, at T = 50 on Input I with five resources, the estimated reward difference is −7.00 [−9.37, −4.63].

**Suggested figure caption.** Empirical terminal LP gaps, stockout counts and inventory trajectories on continuous inputs. Lines and shaded bands in the first two columns give sample means and pointwise 95% confidence intervals across 100 independent seeds. The third column shows a single resource trajectory on one matched path at T = 50,000. The terminal LP relaxes integrality and intermediate inventory constraints.

## Continuous design changes from the original manuscript

| Item | Original description | Evidence from this repository |
|---|---|---|
| Replicates | 500 | 100 distinct seed IDs per cell, 2000–2099. No extra replicates are inferred. |
| Noise in Input II | Variance 5 per the table footnote | NumPy uses standard deviation 5, hence variance 25. The selected raw records and 12 small LP re-solves support the generator convention. |
| Baseline information | Expected future supply | The supplied baseline initializes its budget with realized total supply. It therefore has additional information. |
| Period timing | Supply before acceptance | Both legacy policies enforce the more conservative pre-refill inventory check. |
| Empirical regret | A reader could infer the exact hindsight comparison | The archived benchmark is the fractional terminal LP. Its gap upper bounds regret. The paired difference in rewards is independent of the shared benchmark. |
| Dominance | Consistently lower regret | Some short horizons favor the baseline. Qualify the comparison by horizon. |
| Distribution class | Both described as non-degenerate bounded inputs | Untruncated Gaussian requirements and noise have unbounded support. Describe Input II as a stress test. |

The archive cannot certify why these discrepancies arose. Either describe the archived configuration precisely, or regenerate the continuous simulations under a revised protocol before making claims for a 500-trial design, a different noise variance or a baseline with expected future supply. The manuscript and response are maintained separately.
