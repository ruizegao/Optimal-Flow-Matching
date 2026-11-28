"""Publication-oriented plots from completed frozen baseline measurements."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from .analyze_baseline import ROW_INVERSE_TARGET, read_device

COLORS = {
    "plain": "#315a99", "wolfe": "#16776c", "retry": "#8052a1",
    "mlp": "#d16920", "mlp-retry": "#bd3e63", "nesterov": "#77621f",
}
LABELS = {"plain": "Plain", "wolfe": "Strong Wolfe", "retry": "Retry",
          "mlp": "MLP", "mlp-retry": "MLP + Retry", "nesterov": "Nesterov"}
CHECKPOINTS = ("plain", "mlp-retry")


def plottable(rows, x, y, *, xlog=False, ylog=False):
    values = rows[[x, y]]
    finite = np.isfinite(values).all(axis=1)
    keep = finite.copy()
    if xlog:
        keep &= values[x] > 0
    if ylog:
        keep &= values[y] > 0
    return rows.loc[keep], int((~finite).sum()), int((finite & ~keep).sum())


def scatter(ax, rows, x, y, xlabel, ylabel, *, xlog=False, ylog=True):
    visible, missing, nonpositive = plottable(rows, x, y, xlog=xlog, ylog=ylog)
    for method, points in visible.groupby("solver"):
        ax.scatter(points[x], points[y], s=20, color=COLORS[method], alpha=.72, linewidths=0)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if len(visible):
        ax.set(xscale="log" if xlog else "linear", yscale="log" if ylog else "linear")
    ax.text(.02, .02, f"{len(visible)}/{len(rows)} plotted · {missing} missing · {nonpositive} nonpositive",
            transform=ax.transAxes, fontsize=8, color="#444444", backgroundcolor="white")
    ax.grid(alpha=.22)


def save(fig, directory, filename):
    with (directory / f"{filename}.png").open("xb") as stream:
        fig.savefig(stream, format="png", dpi=210)
    plt.close(fig)


def legend(fig, methods):
    handles = [Line2D([], [], marker="o", linestyle="", color=COLORS[m], label=LABELS[m])
               for m in COLORS if m in methods]
    fig.legend(handles=handles, loc="outside upper center", ncols=max(1, len(handles)), frameon=False)


def paired_scatter(directory, filename, rows, x, y, xlabel, ylabel, **options):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for checkpoint, ax in zip(CHECKPOINTS, axes):
        scatter(ax, rows[rows.checkpoint == checkpoint], x, y, xlabel, ylabel, **options)
        ax.set_title(f"{LABELS[checkpoint]} checkpoint · CUDA FP32 · batch 8")
    legend(fig, set(rows.solver))
    save(fig, directory, filename)


def compare_layouts(directory, samples):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for checkpoint, ax in zip(CHECKPOINTS, axes):
        subset = samples[samples.checkpoint == checkpoint]
        for method, rows in subset.groupby("solver"):
            medians = rows.groupby("layout").solution_error_l2.median()
            for layout, value in medians.items():
                if np.isfinite(value) and value > 0:
                    ax.scatter(int(layout.split("_")[1]), value, color=COLORS[method], alpha=.7)
        ax.set(title=f"{LABELS[checkpoint]} checkpoint · CUDA FP32", xlabel="Batch size",
               ylabel="Median inverse L² error", xticks=[1, 4, 8], yscale="log")
        ax.text(.02, .02, f"{subset.solution_error_l2.notna().sum()}/{len(subset)} rows scored",
                transform=ax.transAxes, fontsize=8)
        ax.grid(alpha=.22)
    legend(fig, set(samples.solver))
    save(fig, directory, "individual-vs-batched")


def coverage_chart(directory, samples):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    stress = samples[(samples.solver == "nesterov") & (samples.t > 0)]
    for checkpoint, ax in zip(CHECKPOINTS, axes):
        rows = stress[stress.checkpoint == checkpoint]
        groups = list(rows.groupby("cohort"))
        for index, (cohort, group) in enumerate(groups):
            scored = group.solution_error_l2.dropna()
            certificate = group.solver_status.eq("certificate_met").sum()
            accurate = scored.le(ROW_INVERSE_TARGET).sum()
            ax.bar(index - .19, certificate / len(group), .35, color="#77621f", label="Certificate" if index == 0 else None)
            ax.text(index - .19, certificate / len(group) + .03, f"{certificate}/{len(group)}",
                    ha="center", fontsize=8)
            if len(scored):
                ax.bar(index + .19, accurate / len(scored), .35, color="#16776c",
                       label="Inverse L² ≤ 0.01" if index == 0 else None)
                ax.text(index + .19, accurate / len(scored) + .03, f"{accurate}/{len(scored)}",
                        ha="center", fontsize=8)
            else:
                ax.text(index + .19, .03, "unscored", ha="center", fontsize=8)
        ax.set(title=f"{LABELS[checkpoint]} checkpoint · CUDA FP32", ylabel="Fraction",
               ylim=(0, 1.16), xticks=range(len(groups)), xticklabels=[g[0].replace("_", " ") for g in groups])
        ax.legend(handles=[Patch(color="#77621f", label="Certificate"),
                           Patch(color="#16776c", label="Inverse L² ≤ 0.01")], fontsize=8)
    save(fig, directory, "nesterov-accuracy-coverage")


def render(run):
    samples, calls = read_device(run / "cuda")
    output = run / "figures"
    output.mkdir(exist_ok=False)
    ordinary = samples[samples.cohort == "full_range"]
    focus = ordinary[ordinary.layout == "batch_8"]
    work = calls[(calls.cohort == "full_range") & (calls.layout == "batch_8")]
    for file, x, y, label_x, label_y, xlog in (
        ("inverse-vs-time", "t", "solution_error_l2", "Interpolation time", "Inverse L² error", False),
        ("velocity-vs-time", "t", "stabilized_velocity_vector_error_l2", "Interpolation time", "OFM vector L² error", False),
        ("residual-vs-inverse", "residual_l2", "solution_error_l2", "Residual L²", "Inverse L² error", True),
        ("residual-vs-gradient", "residual_l2", "gradient_relative_l2", "Residual L²", "Relative parameter-gradient error", True),
        ("curvature-vs-inverse", "hessian_min_eigenvalue", "solution_error_l2", "Minimum local curvature", "Inverse L² error", True),
    ):
        paired_scatter(output, file, focus, x, y, label_x, label_y, xlog=xlog)
    paired_scatter(output, "conditioning-vs-closures", work[work.solver != "nesterov"],
                   "max_condition", "closure_evaluations", "Max local condition number", "Closures per call", xlog=True)
    paired_scatter(output, "conditioning-vs-gradient-samples", work[work.solver == "nesterov"],
                   "max_condition", "gradient_samples", "Max local condition number", "Gradient samples per call", xlog=True)
    paired_scatter(output, "runtime-vs-gradient", work[work.gradient_scope == "full_batch"],
                   "inverse_seconds", "gradient_relative_l2", "Total inverse seconds",
                   "Relative mean batch-gradient error", xlog=True)
    compare_layouts(output, ordinary)
    coverage_chart(output, samples[samples.layout == "batch_1"])
    mlp = work[(work.checkpoint == "mlp-retry") & work.solver.isin(["plain", "retry", "mlp", "mlp-retry"])]
    fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
    scatter(ax, mlp, "inverse_seconds", "gradient_relative_l2", "Total inverse seconds",
            "Relative mean batch-gradient error", xlog=True)
    ax.set_title("Matching MLP initialization · CUDA FP32 · batch 8")
    legend(fig, set(mlp.solver))
    save(fig, output, "mlp-initialization")

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for i, checkpoint in enumerate(CHECKPOINTS):
        scatter(axes[i, 0], focus[focus.checkpoint == checkpoint], "t", "solution_error_l2",
                "Interpolation time", "Inverse L² error")
        scatter(axes[i, 1], work[(work.checkpoint == checkpoint) & (work.gradient_scope == "full_batch")],
                "inverse_seconds", "gradient_relative_l2", "Total inverse seconds",
                "Relative mean batch-gradient error", xlog=True)
        for axis in axes[i]:
            axis.set_title(f"{LABELS[checkpoint]} checkpoint · CUDA FP32 · batch 8")
    legend(fig, set(focus.solver))
    save(fig, output, "overview")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    render(parser.parse_args().run)


if __name__ == "__main__":
    main()
