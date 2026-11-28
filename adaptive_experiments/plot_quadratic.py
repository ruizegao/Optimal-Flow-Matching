"""Plot measured baseline results without filling missing or zero-valued log data."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PAIR_KEYS = [
    "cohort", "dimension", "seed", "time", "potential_condition",
    "potential_min_curvature", "gradient_tolerance",
]


def positive(data, *columns):
    return data.dropna(subset=list(columns)).loc[(data[list(columns)] > 0).all(axis=1)]


def plot(csv_path, output):
    data = pd.read_csv(csv_path)
    data = data.loc[data.cohort == "main"]
    finite = data.loc[data.status != "failed"]
    methods = dict(tuple(finite.groupby("method")))
    constraints = finite.drop_duplicates(["potential_condition", "time"])
    fig, axes = plt.subplots(3, 2, figsize=(12, 13), layout="constrained")
    for condition, rows in constraints.groupby("potential_condition"):
        axes[0, 0].scatter(rows.time, rows.hessian_condition, s=17, label=f"κ(A) = {condition:g}")
    axes[0, 0].set(xlabel="Time", ylabel="κ(Hₜ)", yscale="log", title="Interpolation Hessian conditioning")
    axes[0, 0].legend()
    for method, rows in methods.items():
        for axis, x, y in (
            (axes[0, 1], "time", "solution_error_l2"),
            (axes[1, 0], "residual_l2", "solution_error_l2"),
            (axes[1, 1], "hessian_condition", "closure_evaluations"),
            (axes[2, 0], "closure_evaluations", "solution_error_l2"),
        ):
            points = positive(rows, y) if x == "time" else positive(rows, x, y)
            axis.scatter(points[x], points[y], s=9, alpha=0.32, label=method)
    axes[0, 1].set(xlabel="Time", ylabel="Solution error L²", yscale="log", title="Solution error by time")
    axes[1, 0].set(xlabel="Residual L²", ylabel="Solution error L²", xscale="log", yscale="log",
                   title="Residual and reference error")
    axes[1, 1].set(xlabel="κ(Hₜ)", ylabel="Closure evaluations", xscale="log", yscale="log",
                   title="Solver work by conditioning")
    axes[2, 0].set(xlabel="Closure evaluations", ylabel="Solution error L²", xscale="log", yscale="log",
                   title="Work versus accuracy")
    for axis in (axes[0, 1], axes[1, 0], axes[1, 1], axes[2, 0]):
        if methods:
            axis.legend()
    pairs = finite.pivot(index=PAIR_KEYS, columns="method", values="solution_error_l2")
    if {"plain", "strong_wolfe"} <= set(pairs):
        pairs = positive(pairs, "plain", "strong_wolfe")
        if not pairs.empty:
            lo, hi = pairs.min().min(), pairs.max().max()
            axes[2, 1].plot([lo, hi], [lo, hi], color="0.5", linestyle="--", label="Equal error")
            axes[2, 1].scatter(pairs.plain, pairs.strong_wolfe, s=9, alpha=0.38)
            axes[2, 1].legend()
    axes[2, 1].set(xlabel="Plain error L²", ylabel="Strong Wolfe error L²", xscale="log", yscale="log",
                   title="Paired solver accuracy")
    for axis in axes.flat:
        axis.grid(alpha=0.2)
    fig.suptitle("Quadratic OFM inverse · Main sweep\n"
                 "Positive finite measurements on log axes. Full rows and statuses are in the CSV.")
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    plot(args.run_dir / "measurements.csv", args.run_dir / "quadratic.png")


if __name__ == "__main__":
    main()
