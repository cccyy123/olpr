# Online Linear Programming with Replenishment

Reproducible experiments for Reviewer 1, comments 3.5(a) and 3.5(c). The finite-support study uses new simulations. The continuous-input study reanalyzes the original seed-level records, preserving the archived code and plots.

[Figure booklet](outputs/review/figures.pdf) · [Results and manuscript notes](docs/results.md) · [Model and computation](docs/methods.md) · [Original runner](docs/legacy.md) · [Working conventions](AGENTS.md)

## Reproduce

Use Python 3.12 and run from the repository root. The revision workflow does not require PuLP, CBC or a commercial solver.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-review.txt
python -m unittest discover -s tests -v
python -m olpr all
python -m olpr.audit
```

The full run uses a few GB of RAM. It regenerates files under `outputs/review/`. For a quick end-to-end check, reduce the finite simulation grid and write to a different directory.

```bash
python -m olpr all --config configs/smoke.json --out outputs/smoke
python -m olpr.audit --out outputs/smoke
```

For a single step, use `python -m olpr archive` to extract the archived observations, `python -m olpr finite` to run both discrete models, or `python -m olpr plot` to rebuild summaries and figures from saved observations. Keep the same config and output directory for all steps. The full command executes those three steps in order. Archived observations are needed only for extraction and the independent archive audit.

## Experiments

| Question | Design | Comparison |
| --- | --- | --- |
| Does the timing of supply matter on the Section 5.2 instance? | 10,000 paired samples at each of 7 horizons, 32 to 2,048 | The best policy knowing the distribution under each timing regime, with identical total supply |
| How do three online rules perform on a non-degenerate instance? | 1,000 paired paths at each of 10 horizons, 512 to 262,144 | Algorithms 1 and 2 with practical constants and adapted AIR, all against the same prefix-feasible integer optimum |
| How uncertain are the continuous-input plots? | Inputs I and II, 5 and 10 resources, 33 horizons, 100 matched seeds each | Terminal LP gaps, stockouts and paired reward differences with pointwise 95% intervals |

The timing comparison holds the arrival law and order sequence fixed. Each policy faces the hindsight optimum for its own supply path. The two finite panels use different order laws and different policies. Their vertical scales should be read separately.

## Figures

![Finite support](outputs/review/figures/finite_support.png)

| File in `outputs/review/figures/` | Use |
| --- | --- |
| [finite_degenerate.pdf](outputs/review/figures/finite_degenerate.pdf) | Section 7.1, supply timing and optimal online policies |
| [finite_nondegenerate.pdf](outputs/review/figures/finite_nondegenerate.pdf) | Section 7.1, unknown-distribution policy comparison |
| [finite_support.pdf](outputs/review/figures/finite_support.pdf) | Combined preview of the two finite experiments |
| [continuous_m5.pdf](outputs/review/figures/continuous_m5.pdf) | Section 7 layout, including both input models |
| [continuous_m10.pdf](outputs/review/figures/continuous_m10.pdf) | EC.6 layout |
| [continuous_paired.pdf](outputs/review/figures/continuous_paired.pdf) | Paired reward gain with short horizons shown separately |
| `panels/` | 12 individual panels in PDF and PNG for typesetting |

The continuous figures use the saved terminal LP benchmark. The [results notes](docs/results.md) document the trial count, noise parameterization and baseline information used in those runs.

## Layout

```text
configs/                Paper and smoke grids
olpr/
  __main__.py           Stage selection and manifest
  archive.py            Archive filters, data validation, stockouts and trajectories
  finite.py             Models, exact hindsight, Bellman recursion, Algorithms 1 and 2, AIR
  runner.py             Trial generation and CSV export
  summary.py            Matched comparisons and Student intervals
  figures.py            Headless rendering of all panels
  audit.py              Output checks and independent LP solves
tests/                  Exhaustive small instances and statistical checks
outputs/review/
  data/                 Per-path CSVs, inventory traces, summaries and design
  figures/              PDF and PNG exports
  figures.pdf           Five-page booklet
  manifest.json         Versions and hashes of inputs, code and tables
exp_results/            Original exp40, exp42 and exp43 archives
docs/                   Methods, findings and original instructions
```

The historical top-level scripts keep their paths for compatibility. See [legacy.md](docs/legacy.md) for the original sweeps. The archived plotting scripts write into the original plot directories. The revision pipeline writes separately.
