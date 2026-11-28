"""Summarize completed paired frozen-model runs without mixing work units."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

STRATA = ["device", "dtype", "checkpoint", "solver", "layout", "cohort"]
CALL_KEYS = STRATA + ["batch_id"]
SAMPLE_METRICS = (
    "solution_error_l2", "stabilized_velocity_vector_error_l2", "residual_l2", "residual_inf",
    "objective_gap", "gradient_error_l2", "gradient_relative_l2", "gradient_cosine",
)
BATCH_GRADIENTS = ("gradient_error_l2", "gradient_relative_l2", "gradient_cosine")
WORK_METRICS = (
    "solver_seconds", "inverse_seconds", "warm_start_seconds", "smoothness_seconds",
    "diagnostic_seconds", "wrapper_calls", "closure_evaluations", "optimizer_iterations",
    "gradient_evaluation_calls", "gradient_samples", "nesterov_updates",
)
RELATIONSHIPS = (
    ("t", "solution_error_l2"), ("t", "stabilized_velocity_vector_error_l2"),
    ("hessian_min_eigenvalue", "solution_error_l2"), ("residual_l2", "solution_error_l2"),
    ("residual_l2", "gradient_relative_l2"), ("stabilized_velocity_vector_error_l2", "gradient_relative_l2"),
)
# Illustrative thresholds for retrospective counts, not solver or acceptance settings.
ROW_INVERSE_TARGET = 0.01
ROW_GRADIENT_TARGET = 0.01


def finite_values(values):
    values = pd.to_numeric(values, errors="coerce")
    return values[np.isfinite(values)]


def distribution(values):
    clean = finite_values(values)
    return {
        "n": len(clean), "total_n": len(values),
        "zeros": int((clean == 0).sum()), "missing_or_nonfinite": len(values) - len(clean),
        "median": clean.median(), "p90": clean.quantile(.9),
        "p95": clean.quantile(.95), "max": clean.max(),
    }


def prepare(samples, calls, inputs):
    if calls.duplicated(CALL_KEYS).any():
        raise ValueError("Duplicate solver-call key")
    if samples.duplicated(CALL_KEYS + ["sample_id"]).any():
        raise ValueError("Duplicate sample within a solver call")
    counts = samples.groupby(CALL_KEYS).size().rename("observed_size")
    calls = calls.join(counts, on=CALL_KEYS).copy()
    if not calls["observed_size"].eq(calls["batch_size"]).all() or len(counts) != len(calls):
        raise ValueError("Sample rows do not match recorded call sizes")
    samples = samples.merge(inputs[["sample_id", "time_bin", "seed"]], on="sample_id",
                            validate="many_to_one", how="left")
    if samples["seed"].isna().any():
        raise ValueError("Sample is missing from input manifest")
    # Never use reference-dependent values from an unaccepted reference or nonfinite return.
    valid = samples["reference_accepted"].eq(True) & samples["finite"].eq(True)
    for metric in (*SAMPLE_METRICS[:2], "objective_gap", *BATCH_GRADIENTS):
        samples.loc[~valid, metric] = np.nan
    components = calls[["warm_start_seconds", "smoothness_seconds"]].fillna(0)
    calls["inverse_seconds"] = calls["solver_seconds"] + components.sum(axis=1)
    calls = calls.join(samples.groupby(CALL_KEYS)["local_condition_number"].max().rename("max_condition"),
                       on=CALL_KEYS)
    return samples, calls


def summaries(samples, calls):
    accuracy, work, coverage, relationships, opportunities, time_bins = [], [], [], [], [], []
    for group, rows in samples.groupby(STRATA, sort=True):
        tag = dict(zip(STRATA, group))
        for metric in SAMPLE_METRICS:
            accuracy.append(tag | {"level": "sample", "metric": metric} | distribution(rows[metric]))
        for bin_name, members in rows.groupby("time_bin"):
            for metric in SAMPLE_METRICS:
                time_bins.append(tag | {"time_bin": bin_name, "metric": metric} | distribution(members[metric]))
        status = rows["solver_status"]
        unsuccessful = (status.isin({"solver_exception", "nonfinite_return", "row_update_cap", "row_uncertified"})
                        | rows["postcheck_residual_inf_met"].eq(False) | rows["finite"].eq(False))
        coverage.append(tag | {
            "sample_n": len(rows), "accepted_reference_n": int(rows["reference_accepted"].eq(True).sum()),
            "nonfinite_return_n": int(status.eq("nonfinite_return").sum()),
            "exception_n": int(status.eq("solver_exception").sum()),
            "any_unscorable_diagnostics_n": int(rows["diagnostic_status"].ne("ok").sum()),
            "unsuccessful_n": int(unsuccessful.sum()), "unsuccessful_fraction": unsuccessful.mean(),
            "nesterov_certificate_n": int(status.eq("certificate_met").sum()),
            "nesterov_positive_time_n": int(rows["t"].gt(0).sum()) if tag["solver"] == "nesterov" else None,
            "time_bypass_n": int(status.eq("time_bypass").sum()),
        })
        for x, y in RELATIONSHIPS:
            pair = rows[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
            relationships.append(tag | {"x": x, "y": y, "pair_n": len(pair),
                                        "spearman": pair[x].corr(pair[y], method="spearman")
                                        if len(pair) > 2 and pair[x].nunique() > 1 and pair[y].nunique() > 1 else None})
    for group, rows in calls.groupby(STRATA, sort=True):
        tag = dict(zip(STRATA, group))
        for scope, members in rows.groupby("gradient_scope"):
            for metric in BATCH_GRADIENTS:
                accuracy.append(tag | {"level": scope, "metric": metric} | distribution(members[metric]))
        retries = finite_values(rows["retry_count"])
        cap = rows["cap_hit"].dropna()
        for metric in WORK_METRICS:
            values = finite_values(rows[metric])
            work.append(tag | {"metric": metric, "sum": values.sum(min_count=1),
                               "calls": len(rows), "samples": rows["batch_size"].sum(),
                               "retry_count": retries.sum(min_count=1), "retry_call_n": len(retries),
                               "cap_count": int(cap.eq(True).sum()), "cap_call_n": len(cap)} |
                        distribution(rows[metric]))
        for metric in ("closure_evaluations", "gradient_samples"):
            pair = rows[["max_condition", metric]].replace([np.inf, -np.inf], np.nan).dropna()
            relationships.append(tag | {"x": "max_condition", "y": metric, "pair_n": len(pair),
                                        "spearman": pair["max_condition"].corr(pair[metric], method="spearman")
                                        if len(pair) > 2 and pair["max_condition"].nunique() > 1
                                        and pair[metric].nunique() > 1 else None})
    retry_counts = calls.set_index(CALL_KEYS)["retry_count"]
    for key, rows in samples.groupby(CALL_KEYS, sort=True):
        good = rows["solution_error_l2"].notna() & rows["gradient_relative_l2"].notna()
        inverse_bad = rows["solution_error_l2"].gt(ROW_INVERSE_TARGET)
        gradient_bad = rows["gradient_relative_l2"].gt(ROW_GRADIENT_TARGET)
        passed = int((good & ~inverse_bad & ~gradient_bad).sum())
        failed = int((good & (inverse_bad | gradient_bad)).sum())
        retry_without_trigger = key[3] in {"retry", "mlp-retry"} and retry_counts.loc[key] == 0
        opportunities.append(dict(zip(CALL_KEYS, key)) | {
            "rows": len(rows), "joint_scored": int(good.sum()), "both_targets_met": passed,
            "either_target_missed": failed, "mixed_batch": passed > 0 and failed > 0,
            "inverse_scored": int(rows["solution_error_l2"].notna().sum()),
            "inverse_target_missed": int(inverse_bad.sum()),
            "gradient_target_missed": int(gradient_bad.sum()),
            "no_retry_inverse_misses": int(inverse_bad.sum()) if retry_without_trigger else None,
            "no_retry_gradient_misses": int(gradient_bad.sum()) if retry_without_trigger else None,
        })
    comparisons = []
    pair_keys = [key for key in STRATA if key != "layout"] + ["sample_id"]
    metrics = ("solution_error_l2", "gradient_relative_l2")
    singleton = samples.loc[samples.layout == "batch_1", pair_keys + list(metrics)]
    for layout, batched in samples.loc[samples.layout != "batch_1"].groupby("layout"):
        joined = batched.merge(singleton, on=pair_keys, suffixes=("", "_single"), validate="one_to_one")
        for key, rows in joined.groupby(STRATA):
            tag = dict(zip(STRATA, key))
            for metric in metrics:
                delta = rows[metric] - rows[f"{metric}_single"]
                comparisons.append(tag | {"metric": metric, "worse_batched_n": int(delta.gt(0).sum()),
                                          "better_batched_n": int(delta.lt(0).sum())} | distribution(delta))
    return {
        "accuracy": accuracy, "work": work, "coverage": coverage, "relationships": relationships,
        "opportunities": opportunities, "time_bins": time_bins, "paired_layouts": comparisons,
    }


def read_device(path):
    samples = pd.read_csv(path / "samples.csv")
    calls = pd.read_csv(path / "batches.csv")
    inputs = pd.read_json(path / "inputs.json")
    return prepare(samples, calls, inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    for device in ("cuda", "cpu"):
        path = args.run / device
        if not (path / "batches.csv").exists():
            continue
        samples, calls = read_device(path)
        for name, rows in summaries(samples, calls).items():
            pd.DataFrame(rows).to_csv(path / f"summary-{name}.csv", index=False, mode="x")


if __name__ == "__main__":
    main()
