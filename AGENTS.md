# Experiment workspace

This repository contains the simulation code for Online Linear Programming with Replenishment. The parent workspace also contains independent manuscript and response projects.

## Where to work

- Put new methods in `olpr/finite.py`, archived input parsing in `olpr/archive.py`, analysis in `olpr/summary.py`, and plotting in `olpr/figures.py`. Keep simulation logic independent of rendering.
- Use `configs/paper.json` for reported results. Give new designs their own config and output directory. Record the seed, parameters and number of trials.
- Keep the imported top-level scripts and `exp_results/exp40`, `exp42`, `exp43` intact. These are the provenance of the continuous plots. Avoid running legacy plots in place.
- Work from the repository root. The revision dependencies and the original solver requirements are separate. The plots use a noninteractive backend.
- The manuscript and response are separate Git repositories. Do not copy figures into them, edit manuscripts, commit or push unless requested. Follow the parent workspace rules on scope, credentials and revision colors.

## Scientific conventions

- Period supply arrives before the decision. A path must satisfy every prefix constraint. The practical Algorithm 2 implementation conservatively checks pre-refill inventory as in the pseudocode.
- The finite benchmark is the exact integer optimum for each supply schedule. `hindsight` and `batch_plan` exploit the specific order types in `docs/methods.md`. Re-derive them before changing rewards or resource incidence.
- The hard case pairs identical orders across timing regimes and uses a separate distribution-aware optimal policy for each. Use only even horizons in the Bellman experiment. Its memory grows cubically with the largest horizon.
- In the regular case, replay Algorithms 1 and 2 and adapted AIR on the same three-type orders. The policies do not receive the type probabilities. Use the same pre-refill check for all three. Keep AIR's virtual budget separate from physical inventory. Test the closed-form LP against an independent solver after changes.
- Preserve seed identifiers. Compute differences within the same trial before constructing intervals. State the sample count, benchmark, direction of subtraction and confidence level. Keep small horizons and non-monotone points.
- The archive measures terminal LP gaps. Use the term regret for the prefix-feasible integer benchmark. Input II uses noise standard deviation 5 in the selected records. Never count inventory paths as additional independent replicates.
- After numerical changes, regenerate the outputs, review plots and update estimates in `docs/results.md`. Do not infer a growth rate or a theorem from the graphs.

## Checks

```bash
python -m unittest discover -s tests -v
python -m olpr all --config configs/smoke.json --out outputs/smoke
python -m olpr.audit --out outputs/smoke
python -m olpr all
python -m olpr.audit
git diff --check
```

Keep the uncertainty bands visible, use separate units for stockouts and rewards, and label individual inventory paths. Inspect PDF and PNG output after layout changes.
