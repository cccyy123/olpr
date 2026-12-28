"""Run after 'python -m olpr all'. Verify exported results and archive provenance."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import t

from utils import distribution_generator_21, distribution_generator_22


def audit(out):
    data = out/"data"
    meta = json.loads((out/"manifest.json").read_text())
    for name, digest in meta["sha256"].items():
        with open(name, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Changed input {name}")
    config = json.loads((data/"design.json").read_text())
    continuous = pd.read_csv(data/"continuous.csv")
    summary = pd.read_csv(data/"continuous_summary.csv")
    assert len(continuous) == 13200 and len(summary) == 792
    assert (summary.n == 100).all()
    for (model, m, T), g in continuous.groupby(["model", "m", "T"]):
        diff = g.reward_our - g.reward_prev
        row, = summary[(summary.model == model) & (summary.m == m) &
                        (summary["T"] == T) & (summary.policy == "paired") &
                        (summary.metric == "gap")].itertuples(index=False)
        lo, hi = t.interval(.95, len(g)-1, loc=diff.mean(), scale=diff.sem())
        np.testing.assert_allclose([row.mean, row.low, row.high], [diff.mean(), lo, hi], atol=1e-8)
    checked = 0
    # Small independent LP re-solves confirm the noise convention and benchmark.
    subset = continuous[(continuous["T"] == 50) & (continuous.seed < 2003)]
    for r in subset.to_dict("records"):
        np.random.seed(r["seed"])
        generate = distribution_generator_21 if r["model"] == "I" else distribution_generator_22
        rewards, a, b, _ = generate(r["T"], r["m"], r["gamma"])
        sol = linprog(-rewards, A_ub=a.T, b_ub=b.sum(axis=0), bounds=(0, 1), method="highs")
        assert sol.success
        np.testing.assert_allclose(-sol.fun, r["reward_bench"], rtol=1e-7, atol=1e-5)
        checked += 1
    assert checked == 12
    stats = pd.read_csv(data/"finite_summary.csv")
    contrasts = 0
    for mode in ["hard", "regular"]:
        table = pd.read_csv(data / f"{mode}.csv")
        settings = config[mode]
        assert sorted(table["T"].unique()) == settings["horizons"]
        assert (table.hindsight-table.reward == table.regret).all()
        for horizon, records in table.groupby("T"):
            wide = records.pivot(index="trial", columns="policy", values="regret")
            assert not wide.isna().any().any()
            if mode == "regular":
                assert set(wide) == {"air","batch","dual"}
                assert (records.groupby("trial").hindsight.nunique() == 1).all()
                wide["air_minus_batch"] = wide.air - wide.batch
                wide["dual_minus_batch"] = wide.dual - wide.batch
            else:
                assert set(wide) == {"gradual","upfront"}
                wide["paired"] = wide.gradual - wide.upfront
            rows = stats[(stats.model == mode) & (stats["T"] == horizon)].set_index("policy")
            assert set(rows.index) == set(wide)
            for name, values in wide.items():
                row = rows.loc[name]
                assert row.n == len(values)
                half = t.isf(.025, len(values)-1)*values.sem()
                np.testing.assert_allclose([row["mean"], row.low, row.high],
                    [values.mean(), values.mean()-half, values.mean()+half], atol=1e-10)
                contrasts += 1
        for (T, policy), g in table.groupby(["T", "policy"]):
            assert set(g.trial) == set(range(settings["paths"]))
            assert (g.hindsight >= g.reward).all()
            if mode == "hard":
                # Soft diagnostic only. An unusual draw does not justify changing seeds.
                deviation = (g.reward.mean()-g.bellman_value.iloc[0])/g.reward.sem()
                print(f"T={T}, {policy}, mean minus Bellman value in SE units: {deviation:+.2f}")
    paths = ["finite_support", "finite_degenerate", "finite_nondegenerate",
             "continuous_m5", "continuous_m10", "continuous_paired"]
    paths.extend(f"panels/{model}_m={m}_{metric}" for model,m,metric in
                 itertools.product(["I","II"],[5,10],["regret","cnt","inventory"]))
    for name in paths:
        for ext in ("pdf","png"):
            assert (out/"figures"/f"{name}.{ext}").stat().st_size > 1000
    print(f"Verified source hashes, 132 continuous contrasts, {contrasts} finite "
          f"intervals, 12 independent LP solves and {2*len(paths)} plot files.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/review"))
    audit(parser.parse_args().out)
