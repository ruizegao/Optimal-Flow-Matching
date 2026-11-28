"""Plot measured spike replay diagnostics, with each capture shown separately."""
import argparse
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd




def plot(run):
    output = run / "figures"
    output.mkdir(exist_ok=False)
    captures = sorted(path for path in run.iterdir() if (path / "references.csv").exists())
    if not captures:
        raise ValueError("No references available")
    for capture in captures:
        methods = {p.name.removeprefix("full-").removesuffix("-diagnostics.csv"): pd.read_csv(p)
                   for p in sorted(capture.glob("full-*-diagnostics.csv"))}
        if not methods:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
        for ax, x, y, xlog in (
            (axes[0, 0], "t", "solution_error_l2", False),
            (axes[0, 1], "residual_l2", "gradient_relative_l2", True),
            (axes[1, 0], "hessian_min_eigenvalue", "solution_error_l2", True),
            (axes[1, 1], "t", "stabilized_velocity_vector_error_l2", False),
        ):
            for method, frame in methods.items():
                if x not in frame or y not in frame:
                    ax.scatter([], [], label=f"{method} 0/{len(frame)}")
                    continue
                keep = frame[x].notna() & frame[y].notna() & (frame[y] > 0)
                keep &= (frame[x].abs() < float("inf")) & (frame[y].abs() < float("inf"))
                if xlog:
                    keep &= frame[x] > 0
                ax.scatter(frame.loc[keep, x], frame.loc[keep, y], s=14, alpha=.7,
                           label=f"{method} {keep.sum()}/{len(frame)}")
            ax.set(xlabel=x.replace("_", " "), ylabel=y.replace("_", " "), yscale="log")
            if xlog:
                ax.set_xscale("log")
            ax.legend(fontsize=7)
            ax.grid(alpha=.2)
        fig.suptitle(f"{capture.name} capture · original batch layout · scored diagnostic rows")
        fig.savefig(output / f"{capture.name}-relationships.png", dpi=220)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        for method, frame in methods.items():
            positive = frame.get("solution_error_l2", pd.Series(dtype=float)).dropna()
            positive = sorted(positive[(positive > 0) & (positive < float("inf"))])
            if positive:
                axes[0].step(positive, pd.Series(range(1, len(positive) + 1)) / len(positive), where="post",
                             label=f"{method} {len(positive)}/{len(frame)}")
            work = json.loads((capture / f"full-{method}-work.json").read_text())
            if positive and work.get("solver_seconds"):
                axes[1].scatter(work["solver_seconds"], pd.Series(positive).median(), label=method)
        axes[0].set(xlabel="Inverse L2 error", ylabel="Fraction of plotted rows", xscale="log")
        axes[1].set(xlabel="Full-batch solver seconds", ylabel="Median selected inverse L2 error", yscale="log")
        for ax in axes[:2]:
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)
        first = "mlp" if capture.name == "mlp" else "plain"
        source = capture / f"full-{first}-assessment.csv"
        archive = pd.read_csv(source if source.exists() else capture / "full-historical-assessment.csv")
        archive = archive[archive.target == "gradient_relative_l2"]
        labels = [f"{r.criterion}\n{r.threshold:g}" for r in archive.itertuples()]
        axes[2].bar(range(len(archive)), archive.fn, label="False negatives")
        axes[2].bar(range(len(archive)), archive.fp, bottom=archive.fn, label="False positives")
        axes[2].set(xticks=range(len(archive)), xticklabels=labels, ylabel="Selected row count")
        axes[2].tick_params(axis="x", labelsize=7, rotation=35)
        axes[2].legend(fontsize=7)
        axes[2].set_title(f"Thresholds on {first} first attempt", fontsize=10)
        fig.suptitle(f"{capture.name} capture · illustrative 1% gradient gate")
        fig.savefig(output / f"{capture.name}-comparison.png", dpi=220)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    plot(parser.parse_args().run)


if __name__ == "__main__":
    main()
