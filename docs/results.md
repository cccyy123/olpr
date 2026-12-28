# Results and manuscript notes

The revision outputs live under [outputs/review](../outputs/review/). Read [methods.md](methods.md) for the two order laws, the exact hindsight calculation, timing and confidence intervals. All intervals below are pointwise 95% Student intervals. Data source for the continuous study is commit `abb3d7a` of the experiment repository.

## R1.3.5(a) — Finite-support evidence

[Figure](../outputs/review/figures/finite_support.pdf) · [Summary CSV](../outputs/review/data/finite_summary.csv)

On the Section 5.2 instance, the only difference between the two treatments is when supply becomes available. The comparison uses 10,000 paired order paths per horizon. Both policies know the law. Hindsight is the feasible integer optimum under the corresponding timing regime.

| T | Gradual supply | Upfront supply | Paired regret difference |
|---:|---:|---:|---:|
| 32 | 0.947 | 0.490 | 0.457 [0.436, 0.478] |
| 128 | 1.903 | 0.664 | 1.240 [1.208, 1.272] |
| 512 | 3.508 | 0.794 | 2.714 [2.666, 2.762] |
| 2,048 | 6.244 | 0.840 | 5.404 [5.328, 5.480] |

At the longest horizon the gradual policy's mean regret is 6.244 [6.168, 6.320], compared with 0.840 [0.816, 0.863] under upfront supply. This illustrates the cost of gradual replenishment even with optimal decisions given the distribution. The tested grid is below the explicit large-horizon threshold of Theorem 3. It cannot establish the asymptotic exponent.

The separate non-degenerate instance uses the three paying types and probabilities (0.2, 0.1, 0.7). The practical Algorithm 2 variant uses one warm-up batch and batch length twice the ceiling of three times log base two of T. Over 1,000 independent paths at each horizon, mean regret is 59.50 [58.87, 60.12] at T = 512 and 127.24 [126.27, 128.21] at T = 262,144. The curve has local decreases. The arrival law, control policy and horizon grid differ from the first panel, so the levels across panels do not identify a causal effect of degeneracy.

**Suggested figure caption.** Finite-support experiments. Panel A compares optimal online policies under gradual and upfront supply for the same total endowment and paired order sequences from Section 5.2. Panel B evaluates the batched policy on a separate instance with a non-degenerate induced LP. Points show mean regret relative to the prefix-feasible integer hindsight optimum. Error bars give pointwise 95% confidence intervals over 10,000 paired paths in A and 1,000 paths in B. Some intervals are narrower than the symbols.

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

## Before incorporating the figures into Section 7 and EC.6

| Item | Manuscript or legacy description | Evidence from this repository |
|---|---|---|
| Replicates | 500 | 100 distinct seed IDs per cell, 2000–2099. No extra replicates are inferred. |
| Noise in Input II | Variance 5 per the table footnote | NumPy uses standard deviation 5, hence variance 25. The selected raw records and 12 small LP re-solves support the generator convention. |
| Baseline information | Expected future supply | The supplied baseline initializes its budget with realized total supply. It therefore has additional information. |
| Period timing | Supply before acceptance | Both legacy policies enforce the more conservative pre-refill inventory check. |
| Empirical regret | A reader could infer the exact hindsight comparison | The archived benchmark is the fractional terminal LP. Its gap upper bounds regret. The paired difference in rewards is independent of the shared benchmark. |
| Dominance | Consistently lower regret | Some short horizons favor the baseline. Qualify the comparison by horizon. |
| Distribution class | Both described as non-degenerate bounded inputs | Untruncated Gaussian requirements and noise have unbounded support. Describe Input II as a stress test. |

The archive cannot certify why these discrepancies arose. Either describe the archived configuration precisely, or regenerate the continuous simulations under a revised protocol before making claims for a 500-trial design, a different noise variance or a baseline with expected future supply. The manuscript and response are maintained separately.
