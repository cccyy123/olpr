"""Read the historical runs without importing or executing the solver scripts."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

PARAMS = {"C3": 5, "C4": 0.3, "C5": 1.7, "Q1": 0.3}
TRACES = {("I", 5): (2020, 3), ("I", 10): (2020, 4),
          ("II", 5): (2021, 4), ("II", 10): (2021, 9)}


def select(records, spec, m):
    keys = dict(PARAMS, m=m, dist_idx=spec["dist_idx"], gamma=spec["gamma"])
    return [r for r in records if all(r[k] == v for k, v in keys.items())]


def extract(config, out, root=Path("exp_results")):
    """Extract matched seed-level rewards and the manuscript's single paths."""
    out.mkdir(parents=True, exist_ok=True)
    tables, traces = [], {}
    for name, spec in config["archive"].items():
        source = root / f"exp{spec['experiment']}/results/results_test.json"
        records = json.loads(source.read_text())
        trace_file = root / f"exp43/results/results_test{spec['dist_idx']}.json.gz"
        with gzip.open(trace_file, "rt") as f:
            series = json.load(f)
        for m in config["dimensions"]:
            frame = pd.DataFrame(select(records, spec, m))
            if frame.empty or frame.duplicated(["seed", "T"]).any():
                raise ValueError(f"Empty or duplicate rows for {name}, m={m}")
            grouped = frame.groupby("T")
            if len(grouped) != 33 or any(set(g.seed) != set(range(2000, 2100)) for _, g in grouped):
                raise ValueError("Expected 100 matching seeds per archived horizon")
            frame["model"] = name
            frame["gap_baseline"] = frame.reward_bench - frame.reward_prev
            frame["gap_two_stage"] = frame.reward_bench - frame.reward_our
            frame["stockouts_baseline"] = frame.cnt_prev
            frame["stockouts_two_stage"] = frame.cnt1 + frame.cnt2
            if not np.isfinite(frame.drop(columns="model").to_numpy()).all():
                raise ValueError("Nonfinite measurement in archive")
            if (frame[["gap_baseline", "gap_two_stage"]] < -1e-5).any().any():
                raise ValueError("Terminal LP below policy reward")
            tables.append(frame)
            seed, j = TRACES[name, m]
            trace, = [r for r in select(series, spec, m) if r["seed"] == seed and r["T"] == 50000]
            for kind in ("l", "l_prev"):
                y = np.array(trace[kind])[:, j]
                if len(y) != 50001 or not np.isfinite(y).all() or y.min() < -1e-6:
                    raise ValueError(f"Invalid inventory trace {name}, m={m}")
                traces[f"{name}_{m}_{kind}"] = y
        del series, trace
    pd.concat(tables).sort_values(["model", "m", "T", "seed"]).to_csv(
        out / "continuous.csv", index=False)
    np.savez_compressed(out / "inventory.npz", **traces)
