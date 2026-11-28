"""Aggregate paired Gaussian measurements and render a compact figure set."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABEL = {"original": "Inherited", "nesterov": "Nesterov", "v1": "AS-LBFGS v1", "tight": "Fixed L-BFGS",
         "selective-fixed": "Selective fixed", "selective-time_scaled": "Selective time-scaled",
         "whole-fixed": "Whole fixed", "whole-time_scaled": "Whole time-scaled"}
COLORS = dict(zip(LABEL, ("#333333", "#8b5a2b", "#767676", "#2e69a7", "#cc553c", "#a34c9b", "#db9c53", "#358a77")))
KEY = ["phase", "checkpoint", "seed", "size", "arm", "family", "manifest"]
METRICS = ["solution_error_l2", "residual_l2", "stabilized_velocity_vector_error_l2",
           "gradient_error_l2", "gradient_relative_l2"]


def finite(values):
    return values[np.isfinite(values)]


def stats(values, name):
    data = finite(values)
    return {f"{name}_{k}": v for k, v in (
        ("n", len(data)), ("median", data.median()), ("p90", data.quantile(.9)),
        ("p95", data.quantile(.95)), ("max", data.max())
    )}


def read(run):
    calls, samples = [], []
    seen = set()
    with (run / "measurements.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            record = json.loads(line)
            key = {k: record[k] for k in KEY}
            identity = tuple(key.values())
            if identity in seen:
                raise ValueError(f"Repeated measurement: {identity}")
            seen.add(identity)
            work = record["work"]
            rounds = work.get("rounds", [])
            initial = work.get("initial", {})
            reference_complete = all(row["reference_accepted"] for row in record["rows"])
            scope = work["gradient_scope"]
            calls.append(key | dict(
                batch_gradient=work.get("gradient_relative_l2") if scope == "full_batch" else None,
                observed_gradient=work.get("gradient_relative_l2"), gradient_scope=scope,
                complete_reference=reference_complete, reference_accepted=sum(row["reference_accepted"] for row in record["rows"]),
                scored=record["scored"], gradient_pairs=work["gradient_pair_count"],
                nonfinite=work["nonfinite_or_missing_rows"], unresolved=work.get("unresolved"),
                work=work.get("gradient_samples"), runtime=work["end_to_end_seconds"],
                solver=work.get("solver_seconds"), warm=work.get("warm_start_seconds"),
                smoothness=work.get("smoothness_seconds"), management=work.get("assessment_and_management_seconds"),
                assessment_seconds=work.get("assessment_seconds"), diagnostics=work["diagnostic_seconds"],
                initial_work=initial.get("gradient_samples"), refinement_work=work.get("refinement", {}).get("gradient_samples"),
                assessment_work=(work["initial_assessment"]["gradient_samples"]
                                 + sum(r.get("assessment_gradient_samples", 0) for r in rounds))
                if "initial_assessment" in work else None,
                selected_rows=sum(len(r["selected"]) for r in rounds),
                failed_initial=(sum(s not in {"analytic_zero", "stationarity_met", "velocity_bound_met"}
                                    for s in work["initial_status"]) / record["size"])
                if "initial_status" in work else None,
                restarted=sum(r.get("requested_restarts", 0) + r.get("safety_restarts", 0)
                              + r.get("nonfinite_restarts", 0) for r in rounds),
                restart_work=work.get("restart_solver_gradient_samples"),
                closure=work.get("closure_evaluations"), iterations=work.get("optimizer_iterations"),
                overshoot=work.get("overshoot", {}).get("gradient_samples"),
                residual_max=work.get("residual_max"), termination=work.get("termination"),
            ))
            for row in record["rows"]:
                samples.append(key | row)
    calls = pd.DataFrame(calls)
    samples = pd.DataFrame(samples)
    for name in calls.columns.difference(KEY + ["gradient_scope", "complete_reference", "termination"]):
        calls[name] = pd.to_numeric(calls[name], errors="coerce")
    calls["work_per_row"] = calls.work / calls["size"]
    for metric in METRICS:
        if metric not in samples:
            samples[metric] = np.nan
        samples[metric] = pd.to_numeric(samples[metric], errors="coerce")
        if metric != "residual_l2":
            samples.loc[~samples.reference_accepted, metric] = np.nan
    return calls, samples


def summarize(calls, samples, cfg):
    table = []
    group = ["phase", "checkpoint", "size", "arm", "family"]
    for key, frame in calls.groupby(group, sort=False):
        rows = samples
        for k, v in zip(group, key):
            rows = rows[rows[k] == v]
        item = dict(zip(group, key)) | dict(
            batches=len(frame), rows=len(rows), accepted_references=int(rows.reference_accepted.sum()),
            nonfinite_rows=int(frame.nonfinite.sum()), unresolved_rows=frame.unresolved.sum(min_count=1),
            incomplete_batch_gradient=int(frame.batch_gradient.isna().sum()))
        for metric in METRICS:
            item.update(stats(rows[metric], metric))
        for metric in ("batch_gradient", "observed_gradient", "work_per_row", "runtime", "solver", "management",
                       "warm", "smoothness", "assessment_work", "refinement_work", "closure", "iterations",
                       "failed_initial", "selected_rows", "overshoot"):
            item.update(stats(frame[metric], metric))
        for level in cfg["illustrative_batch_gradient_gates"]:
            item[f"batch_gradient_le_{level:g}"] = int((frame.batch_gradient <= level).sum())
        for metric, levels in (("gradient_relative_l2", cfg["illustrative_row_gradient_gates"]),
                               ("solution_error_l2", cfg["illustrative_inverse_gates"])):
            for level in levels:
                item[f"{metric}_le_{level:g}"] = int((rows[metric] <= level).sum())
        table.append(item)
    table = pd.DataFrame(table)
    for axis in ("work_per_row", "runtime"):
        mark = []
        for row in table.itertuples():
            peers = table[(table.phase == row.phase) & (table.checkpoint == row.checkpoint) & (table["size"] == row.size)]
            x, y = getattr(row, axis + "_median"), row.batch_gradient_median
            better = peers[(peers.incomplete_batch_gradient == 0) & (peers[axis+"_median"] <= x)
                           & (peers.batch_gradient_median <= y)]
            strict = (better[axis+"_median"] < x) | (better.batch_gradient_median < y)
            mark.append(bool(np.isfinite(x) and np.isfinite(y) and not row.incomplete_batch_gradient and not strict.any()))
        table["pareto_" + axis] = mark
    return table


def pairs(calls):
    ordinary = calls[calls.phase.isin(("development", "heldout"))]
    results = []
    for _, batch in ordinary.groupby(["phase", "checkpoint", "seed", "size"]):
        exists = {r.arm: r for r in batch.itertuples()}
        for a, left in exists.items():
            controls = {"original"} - {a}
            if a.startswith("selective-"):
                controls |= {a.replace("selective-", "whole-", 1), "tight-0.01"}
                if a.endswith("-cheap") or a.endswith("-cheap2"):
                    controls.add("selective-fixed-0.001")
            for b in controls & exists.keys():
                right = exists[b]
                results.append(dict(phase=left.phase, checkpoint=left.checkpoint, seed=left.seed, size=left.size,
                    arm=a, control=b, work_ratio=left.work / right.work if right.work > 0 else np.nan,
                    time_ratio=left.runtime / right.runtime if right.runtime > 0 else np.nan,
                    error_delta=left.batch_gradient-right.batch_gradient,
                    error_ratio=left.batch_gradient/right.batch_gradient if right.batch_gradient > 0 else np.nan,
                    initial_failed_fraction=left.failed_initial, unresolved=left.unresolved))
    return pd.DataFrame(results)


def relationship(samples):
    ordinary = samples[samples.phase.isin(("development", "heldout"))].copy()
    ordinary["time_bin"] = pd.cut(ordinary.t, [-1e-9, .1, .5, .9, .99, 1], right=False)
    ordinary["residual_bin"] = pd.cut(ordinary.residual_l2, [-1e-100, 1e-5, 1e-4, .001, .01, np.inf], right=False)
    groups = ["phase", "checkpoint", "size", "arm", "time_bin", "residual_bin"]
    return pd.DataFrame([dict(zip(groups, key)) | dict(rows=len(f),
            **stats(f.gradient_relative_l2, "gradient"), **stats(f.solution_error_l2, "inverse"))
            for key, f in ordinary.groupby(groups, observed=True)])


def operating_points(table, cfg):
    items = []
    axes = ["phase", "checkpoint", "size", "family"]
    complete = table[(table.incomplete_batch_gradient == 0) & (table.nonfinite_rows == 0)]
    for key, frame in complete.groupby(axes):
        for dimension, bounds in (("accuracy", cfg["illustrative_batch_gradient_gates"]),
                                  ("work", [10, 25, 50])):
            for bound in bounds:
                limit = "batch_gradient_median" if dimension == "accuracy" else "work_per_row_median"
                minimize = "work_per_row_median" if dimension == "accuracy" else "batch_gradient_median"
                feasible = frame[frame[limit] <= bound].sort_values([minimize, limit, "arm"])
                top = feasible.iloc[0] if len(feasible) else {}
                items.append(dict(zip(axes, key)) | dict(dimension=dimension, bound=bound,
                    measured=bool(len(feasible)), arm=top.get("arm"),
                    gradient_error=top.get("batch_gradient_median"), work_per_row=top.get("work_per_row_median"),
                    runtime=top.get("runtime_median")))
    return pd.DataFrame(items)


def paired_intervals(paired):
    items = []
    key_cols = ["checkpoint", "size", "arm", "control"]
    for key, frame in paired[paired.phase == "heldout"].groupby(key_cols):
        item = dict(zip(key_cols, key)) | dict(seeds=frame.seed.nunique())
        for metric in ("work_ratio", "time_ratio", "error_delta", "error_ratio"):
            signed = finite(frame[metric])
            item.update({metric+"_n": len(signed), metric+"_min": signed.min(),
                         metric+"_median": signed.median(), metric+"_max": signed.max()})
        items.append(item)
    return pd.DataFrame(items)

def axes_labels(ax, x, y):
    ax.set(xlabel=x, ylabel=y)
    ax.grid(alpha=.2)


def plots(output, table, samples, paired, calls):
    from matplotlib.lines import Line2D
    output.mkdir(exist_ok=False)
    held = table[table.phase == "heldout"]
    handles = [Line2D([], [], marker="o", linestyle="", color=color, label=LABEL[key]) for key, color in COLORS.items()]
    for metric, xlabel in (("work_per_row", "Median gradient-row evaluations / batch row"),
                            ("runtime", "Median synchronized inverse time (s)")):
        fig, axs = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        for ax, ((checkpoint, size), group) in zip(axs.flat, held.groupby(["checkpoint", "size"])):
            keep = group[(group[metric + "_median"] > 0) & (group.batch_gradient_median > 0)]
            for family, subset in keep.groupby("family"):
                ax.scatter(subset[metric + "_median"], subset.batch_gradient_median,
                           color=COLORS[family], s=24)
            frontier = keep[keep["pareto_"+metric]].sort_values(metric + "_median")
            ax.plot(frontier[metric + "_median"], frontier.batch_gradient_median, color="0.65", linewidth=.8, zorder=0)
            ax.set(title=f"{checkpoint} · batch {size} · {len(keep)}/{len(group)} shown", xscale="log", yscale="log")
            axes_labels(ax, xlabel, "Median relative batch-gradient error")
        fig.legend(handles=handles, loc="outside lower center", ncol=4)
        fig.savefig(output / f"heldout-{metric}.png", dpi=220)
        plt.close(fig)

    anchors = {"original", "tight-0.001", "selective-fixed-0.001", "selective-time_scaled-0.01"}
    fig, axs = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    subset = samples[(samples.phase == "heldout") & (samples["size"] == 32) & samples.arm.isin(anchors)]
    for i, (checkpoint, group) in enumerate(subset.groupby("checkpoint")):
        for j, metric in enumerate(("solution_error_l2", "gradient_relative_l2")):
            ax = axs[i, j]
            keep = group[group[metric] > 0]
            for family, g in keep.groupby("family"):
                ax.scatter(g.t, g[metric], s=9, alpha=.55, color=COLORS[family])
            ax.set(title=f"{checkpoint} · batch 32 · {len(keep)}/{len(group)} shown", yscale="log")
            axes_labels(ax, "Interpolation time", metric.replace("_", " "))
    fig.legend(handles=[h for h in handles if h.get_label() in
               {LABEL[key] for key in subset.family.unique()}], loc="outside lower center", ncol=4)
    fig.savefig(output / "heldout-error-time.png", dpi=220)
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    alloc = paired[(paired.phase == "heldout") & paired.control.str.startswith("whole-")]
    for size, g in alloc.groupby("size"):
        axs[0].scatter(g.initial_failed_fraction, 1-g.work_ratio, s=22, alpha=.65, label=f"batch {size}")
    axs[0].axhline(0., color=".7", linewidth=.8)
    axes_labels(axs[0], "Fraction unresolved after first pass", "Selective work saving vs matched whole")
    if axs[0].get_legend_handles_labels()[0]:
        axs[0].legend()
    added = paired[(paired.phase == "development") & (paired.control == "tight-0.01") &
                   (paired.error_ratio > 0) & (paired.work_ratio > 0)]
    for size, g in added.groupby("size"):
        axs[1].scatter(g.work_ratio, g.error_ratio, s=22, alpha=.65, label=f"batch {size}")
    axs[1].axhline(1., color=".7", linewidth=.8)
    axs[1].set(xscale="log", yscale="log")
    axes_labels(axs[1], "Gradient-row work / first-pass work", "Batch-gradient error / first-pass error")
    if axs[1].get_legend_handles_labels()[0]:
        axs[1].legend()
    fig.savefig(output / "allocation-and-additional-work.png", dpi=220)
    plt.close(fig)

    stress = calls[calls.phase == "historical"]
    if len(stress):
        fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
        for r in stress.itertuples():
            axs[0].scatter(r.work_per_row, r.observed_gradient, label=r.arm)
            axs[1].scatter(r.runtime, r.residual_max, label=r.arm)
        for ax, x, y in zip(axs, ("Gradient-row work / row", "Synchronized inverse time (s)"),
                            ("Relative gradient error · 8 scored rows", "Maximum residual · 1,024 rows")):
            ax.set(yscale="log")
            axes_labels(ax, x, y)
            ax.legend(fontsize=7)
        fig.savefig(output / "historical-recovery.png", dpi=220)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.run / "config.json").read_text(encoding="utf8"))
    calls, samples = read(args.run)
    table = summarize(calls, samples, cfg)
    paired = pairs(calls)
    for name, frame in (("calls", calls), ("samples", samples), ("summary", table),
                        ("paired-effects", paired), ("paired-seed-ranges", paired_intervals(paired)),
                        ("operating-points", operating_points(table, cfg)),
                        ("time-residual-relationships", relationship(samples))):
        frame.to_csv(args.run / f"{name}.csv", mode="x", index=False)
    plots(args.run / "figures", table, samples, paired, calls)


if __name__ == "__main__":
    main()
