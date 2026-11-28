"""Plot smoke accuracy and measured end-to-end cost by checkpoint and device."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot(root):
    directory = root / "figures"
    directory.mkdir(exist_ok=False)
    for case in sorted(root.iterdir()):
        if not case.is_dir() or case == directory:
            continue
        workfiles = sorted(case.glob("*-work.json"))
        layouts = sorted({p.stem.split("-", 1)[0] for p in workfiles})
        for layout in layouts:
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
            for path in [p for p in workfiles if p.stem.startswith(layout + "-")]:
                arm = path.stem.removeprefix(layout + "-").removesuffix("-work")
                work = json.loads(path.read_text(encoding="utf8"))
                samples = pd.read_csv(case / f"{layout}-{arm}-samples.csv")
                if "rounds" in work:
                    selected = [len(row["selected"]) for row in work["rounds"]]
                    axes[0].plot(range(len(selected) + 1), [work["solved_rows"], *selected],
                                 marker="o", label=arm)
                    before = samples.get("first_solution_error_l2", pd.Series(dtype=float))
                    after = samples.get("solution_error_l2", pd.Series(dtype=float))
                    if len(before) and len(after):
                        keep = np.isfinite(before) & np.isfinite(after)
                        axes[1].scatter(before[keep], after[keep], label=f"{arm} ({int(keep.sum())}/{len(samples)})")
                err = work.get("gradient_relative_l2")
                if err is not None and np.isfinite(err):
                    axes[2].scatter(work["end_to_end_seconds"], err, label=arm)
            axes[0].set(xlabel="Pass (0 = initial batch)", ylabel="Rows processed")
            axes[1].set(xlabel="First-pass inverse L2 error", ylabel="Final inverse L2 error",
                        xscale="symlog", yscale="symlog")
            axes[1].set_xscale("symlog", linthresh=1e-8)
            axes[1].set_yscale("symlog", linthresh=1e-8)
            if axes[1].collections:
                upper = max(axes[1].get_xlim()[1], axes[1].get_ylim()[1])
                axes[1].plot([0, upper], [0, upper], color="0.5", linestyle=":", linewidth=.8)
            axes[2].set(xlabel="End-to-end inverse seconds", ylabel="Relative paired batch-gradient error",
                        xscale="log", yscale="symlog")
            axes[2].set_yscale("symlog", linthresh=1e-8)
            for ax in axes:
                if ax.get_legend_handles_labels()[0]:
                    ax.legend(fontsize=6)
                ax.grid(alpha=.2)
            fig.suptitle(f"{case.name} · {layout} · paired scores omit unavailable references")
            fig.savefig(directory / f"{case.name}-{layout}.png", dpi=160)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    plot(parser.parse_args().run)


if __name__ == "__main__":
    main()
