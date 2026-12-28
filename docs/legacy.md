# Online Linear Programming with Replenishment

Experiment code and saved results imported from `final_code.zip`.

## Files

| Path | Contents |
| --- | --- |
| `algorithm.py` | Offline benchmarks, the adapted baseline, and our algorithm |
| `utils.py` | Input distribution generators |
| `multiprocess.py` | Parallel experiment runner and summary plots |
| `bash_exp1.sh`, `bash_exp2.sh` | Original full experiment configurations |
| `plot_1.py`, `plot_2.py` | Regret and stockout plots from archived records |
| `plot_3.py` | Inventory trajectories from archived records |
| `exp_results/` | Original result records and 496 PNG figures |

## Setup

Use Python 3 and run commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The optimization routines use PuLP's `PULP_CBC_CMD` solver. Check that CBC is
available in your environment before running experiments:

```bash
python -c 'import pulp; print(pulp.PULP_CBC_CMD().available())'
```

## Run experiments

A small run (one worker, one seed, one horizon):

```bash
MPLBACKEND=Agg python multiprocess.py \
  --exp_idx 100 --num_threads 1 --num_seeds 1 \
  --dist_idx 1 --ms 5 --Ts 100 --gammas 0
```

Results are written to `exp_results/exp100/`. Choose a new `--exp_idx` to
avoid overwriting archived results. New experiment directories are ignored by Git.

The original full sweeps are:

```bash
MPLBACKEND=Agg bash bash_exp1.sh
MPLBACKEND=Agg bash bash_exp2.sh
```

These scripts request **72 worker processes and 100 seeds**, with horizons up
to 100,000. Reduce `--num_threads` and the parameter grid for a smaller machine.
They write to `exp1` and `exp2`; the archived runs retain their original IDs.

Distribution indices in `multiprocess.py` are:

| Index | Generator | Input |
| --- | --- | --- |
| 0 | `distribution_generator_20` | Uniform rewards/consumption, constant replenishment |
| 1 | `distribution_generator_21` | Uniform rewards/consumption, uniform replenishment |
| 2 | `distribution_generator_22` | Normal consumption, reward equal to total consumption plus normal noise, uniform replenishment |

The runner measures regret against `benchmark_relaxed`, which relaxes both
integrality and intermediate inventory constraints. It is an upper benchmark,
not the exact offline integer optimum with all prefix constraints.

## Replot the saved results

```bash
MPLBACKEND=Agg python plot_1.py  # exp40: regret and stockouts
MPLBACKEND=Agg python plot_2.py  # exp42: regret and stockouts
MPLBACKEND=Agg python plot_3.py  # exp43: inventory trajectories
```

These commands overwrite the corresponding PNGs in the archived plot folders.
The plot scripts retain their original parameter selections. The historical
configuration notes are in `exp_results/README.md`; when those notes disagree
with the saved records, use the records' parameter fields.

The two large JSON files under `exp_results/exp43/results/` are stored as
`.json.gz` to fit individual Git file sizes. Compression is lossless;
`plot_3.py` reads them directly. To obtain the original JSON locally:

```bash
gzip -dk exp_results/exp43/results/results_test1.json.gz
gzip -dk exp_results/exp43/results/results_test2.json.gz
```

## Import notes

The archive's nested Git history and macOS metadata were excluded. The original
algorithms, numerical parameters, saved records, and figures are preserved.
The runner's fixed affinity to CPU IDs 0–79 was removed so it can start on macOS
and machines with fewer CPUs; parallelism remains controlled by `--num_threads`.
Only the large-result loading in `plot_3.py` was changed for gzip storage.
Dependency versions are not an exact reconstruction of the original experiment
environment; the archive did not provide a lockfile.
