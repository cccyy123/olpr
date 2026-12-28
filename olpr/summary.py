"""Pointwise Student intervals. Always pair before aggregating."""
import json

import numpy as np
import pandas as pd
from scipy.stats import t


def summarize(values):
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Need at least two finite observations")
    mean, sd = x.mean(), x.std(ddof=1)
    half = t.ppf(0.975, len(x) - 1) * sd / np.sqrt(len(x))
    return dict(n=len(x), mean=mean, sd=sd, low=mean-half, high=mean+half)


def continuous(data):
    rows = []
    df = pd.read_csv(data / "continuous.csv")
    for (model, m, horizon), group in df.groupby(["model", "m", "T"]):
        if not group.seed.is_unique:
            raise ValueError("Duplicate seed")
        for metric in ("gap", "stockouts"):
            left, right = group[metric+"_baseline"], group[metric+"_two_stage"]
            for policy, x in [("baseline", left), ("two_stage", right), ("paired", left-right)]:
                rows.append(dict(model=model, m=m, T=horizon, metric=metric,
                                 policy=policy, **summarize(x)))
    return pd.DataFrame(rows)


def finite(data):
    rows = []
    design = json.loads((data/"design.json").read_text())
    for mode in ("hard", "regular"):
        df = pd.read_csv(data / f"{mode}.csv")
        if not (df.regret == df.hindsight - df.reward).all() or (df.regret < 0).any():
            raise ValueError("Invalid pathwise regret")
        table = df.pivot(index=["T", "trial"], columns="policy", values="regret")
        expected = {"upfront", "gradual"} if mode == "hard" else {"batch", "dual", "air"}
        if set(table.columns) != expected or sorted(df["T"].unique()) != design[mode]["horizons"]:
            raise ValueError("Rerun the finite stage to generate all horizons and policies")
        if table.isna().any().any():
            raise ValueError("Missing path in paired comparison")
        if mode == "hard":
            table["paired"] = table.gradual - table.upfront
        else:
            if (df.groupby(["T", "trial"]).hindsight.nunique() != 1).any():
                raise ValueError("Inconsistent paired hindsight")
            for name in ("air", "dual"):
                table[name + "_minus_batch"] = table[name] - table.batch
        for horizon, g in table.groupby(level="T"):
            if len(g) != design[mode]["paths"]:
                raise ValueError("Wrong trial count")
            for policy, values in g.items():
                rows.append(dict(model=mode, T=horizon, policy=policy, **summarize(values)))
    return pd.DataFrame(rows)


def results(data):
    a, b = continuous(data), finite(data)
    a.to_csv(data/"continuous_summary.csv", index=False)
    b.to_csv(data/"finite_summary.csv", index=False)
    return a, b
