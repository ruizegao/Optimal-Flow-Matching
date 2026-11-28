"""Paired smoke comparisons of published Gaussian inverse solvers."""

import argparse
from copy import deepcopy
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import torch

from . import production
from .checkpoints import load_gaussian_checkpoint
from .fidelity import EPS, GRADIENT_NORM_FLOOR, gradient_errors, parameter_gradient, point_diagnostics
from .output import create_run_directory
from .reference import ReferenceOptions, solve_reference
from .validate_reference import FULL_RANGE_COUNT, SEED, problems

DEFAULT_ROOT = Path("cc_experiments/results")
CHECKPOINT_METHODS = ("plain", "mlp-retry")
STRESS_TIMES = (0.0, 1e-9, 0.99, 1 - 2**-24, 1.0)


def make_inputs(dtype):
    source = problems()
    ordinary = [row for row in source if row["cohort"] == "full_range"][:3]
    stress_pair = next(row for row in source if row["pair_id"] == FULL_RANGE_COUNT)
    requested = [(row, row["t"], "full_range") for row in ordinary] + [
        (stress_pair, t, "exact_one" if t == 1 else "endpoint_stress") for t in STRESS_TIMES
    ]
    inputs = []
    for sample, (row, time, cohort) in enumerate(requested):
        x0 = torch.tensor(row["x0"], dtype=dtype)
        x1 = torch.tensor(row["x1"], dtype=dtype)
        t = torch.tensor(time, dtype=dtype)
        xt = (1 - t) * x0 + t * x1
        inputs.append({"sample_id": sample, "cohort": cohort, "requested_time": time,
                       "t": t.item(), "x0": x0.tolist(), "x1": x1.tolist(), "xt": xt.tolist()})
    return inputs


def batches(inputs):
    for layout in ("individual", "batched"):
        for cohort in dict.fromkeys(row["cohort"] for row in inputs):
            members = [row for row in inputs if row["cohort"] == cohort]
            groups = [[row] for row in members] if layout == "individual" else [members]
            for group in groups:
                yield layout, cohort, group


def reference_cache(model, gradient_model, inputs, on_reference=None):
    """Compute a single reference and diagnostics per sample before method dispatch."""
    cache = {}
    for row in inputs:
        t = row["t"]
        x0, xt = (torch.tensor(row[k], dtype=torch.float64) for k in ("x0", "xt"))
        result = solve_reference(model, xt, t)
        started = perf_counter()
        w = gradient = None
        if result.accepted:
            _, w = point_diagnostics(model, x0, xt, t, result.z)
            if w is not None:
                gradient = parameter_gradient(gradient_model, result.z, w)
        stored = {k: v for k, v in vars(result).items() if k not in {"z", "trace"}}
        stored.update(sample_id=row["sample_id"], cohort=row["cohort"], t=t, z=result.z.tolist(),
                      accepted=result.accepted, reference_diagnostic_seconds=perf_counter() - started)
        if on_reference is not None:
            on_reference(stored)
        cache[row["sample_id"]] = (result, w, gradient, stored)
    return cache


def evaluate_batch(model, gradient_model, method, group, solution, references):
    """Retain all rows and average gradients only over matched valid rows."""
    sample_rows = []
    candidate_sum = reference_sum = None
    paired_count = 0
    initial = solution.initial.detach().to(device="cpu", dtype=torch.float64)
    coordinates = None if solution.z is None else solution.z.detach().to(device="cpu", dtype=torch.float64)
    updates = solution.work.get("nesterov_updates_per_row", [None] * len(group))
    for index, case in enumerate(group):
        sample = case["sample_id"]
        ref, ref_w, ref_gradient, _ = references[sample]
        x0, xt = (torch.tensor(case[k], dtype=torch.float64) for k in ("x0", "xt"))
        z = None if coordinates is None else coordinates[index]
        diagnostics, w = point_diagnostics(model, x0, xt, case["t"], z, ref)
        gradient = parameter_gradient(gradient_model, z, w) if w is not None and ref_gradient is not None else None
        scores = gradient_errors(gradient, ref_gradient)
        if scores["gradient_status"] in {"ok", "negligible_gradient_norm"}:
            candidate_sum = gradient if candidate_sum is None else candidate_sum + gradient
            reference_sum = ref_gradient if reference_sum is None else reference_sum + ref_gradient
            paired_count += 1
        sample_rows.append({
            "sample_id": sample, "t": case["t"], "initial": initial[index].tolist(),
            "returned_z": None if z is None else z.tolist(), "reference_z": ref.z.tolist(),
            "retry_initial": case["xt"] if solution.work.get("retry_count") else None,
            "solver_status": solution.row_status[index], "reference_status": ref.status,
            "reference_accepted": ref.accepted, "reference_solution_bound": ref.solution_bound,
            "nesterov_updates": updates[index],
            "ihv_error_l2": (w - ref_w).norm().item() if w is not None and ref_w is not None else None,
            "postcheck_residual_inf_met": diagnostics["residual_inf"] <= production.LBFGS_TOLERANCE
            if method != "nesterov" and diagnostics.get("finite") else None,
            **diagnostics, **scores,
        })
    aggregate = gradient_errors(
        candidate_sum / paired_count if paired_count else None,
        reference_sum / paired_count if paired_count else None,
    )
    aggregate.update(
        gradient_pair_count=paired_count,
        gradient_scope="full_batch" if paired_count == len(group) else "matched_subset" if paired_count else "none",
    )
    return sample_rows, aggregate


def smoke(model_root, inputs, device, dtype, *, batch_plan=batches, observer=None, warmup=False):
    sample_rows, batch_rows, reference_rows, checkpoints = [], [], [], {}
    for name in CHECKPOINT_METHODS:
        path = model_root / name / "seed_42" / "model.pt"
        checkpoint = load_gaussian_checkpoint(path, device=device, dtype=dtype)
        # Match the *actual* production weights, including their precision, before promotion.
        diagnostic_model = deepcopy(checkpoint.model).to(device="cpu", dtype=torch.float64)
        gradient_model = deepcopy(diagnostic_model).requires_grad_(True)
        checkpoints[name] = {"path": path.as_posix(), "sha256": sha256(path.read_bytes()).hexdigest(),
                             "completed_updates": checkpoint.next_iteration, "configuration": checkpoint.config}
        identity = {"checkpoint": name, "device": str(device), "dtype": str(dtype)}
        def on_reference(row):
            if observer is not None:
                observer("reference", identity | row)

        if observer is not None:
            observer("checkpoint", identity | checkpoints[name])
        references = reference_cache(diagnostic_model, gradient_model, inputs, on_reference)
        reference_rows.extend(identity | item[3] for item in references.values())
        methods = [method for method in production.METHODS
                   if checkpoint.amortizer is not None or method not in production.AMORTIZED]
        if warmup:
            started = perf_counter()
            for method in methods:
                result = production.solve_production(
                    checkpoint, method, torch.zeros((2, 2), device=device, dtype=dtype),
                    torch.full((2,), 0.25, device=device, dtype=dtype),
                )
                if result.z is None or not result.z.isfinite().all().item():
                    raise RuntimeError(f"{name}/{method} warmup failed: {result.work['error']}")
            if observer is not None:
                observer("warmup", identity | {"seconds": perf_counter() - started, "calls": len(methods)})
        for batch_index, (layout, cohort, group) in enumerate(batch_plan(inputs)):
            xt = torch.tensor([row["xt"] for row in group], device=device, dtype=dtype)
            times = torch.tensor([row["t"] for row in group], device=device, dtype=dtype)
            ids = [row["sample_id"] for row in group]
            offset = batch_index % len(methods) if warmup else 0
            for method in methods[offset:] + methods[:offset]:
                label = identity | {"solver": method, "layout": layout, "cohort": cohort,
                                    "batch_id": f"{layout}-{cohort}-{ids[0]}"}
                solution = production.solve_production(checkpoint, method, xt, times)
                started = perf_counter()
                samples, aggregate = evaluate_batch(diagnostic_model, gradient_model, method, group, solution, references)
                diagnostic_seconds = perf_counter() - started
                sample_rows.extend(label | sample for sample in samples)
                work = label | {"sample_ids": ids, "batch_size": len(ids),
                                "diagnostic_seconds": diagnostic_seconds} | solution.work | aggregate
                batch_rows.append(work)
                if observer is not None:
                    observer("call", {"batch": work, "samples": [label | sample for sample in samples]})
    return sample_rows, batch_rows, reference_rows, checkpoints


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                k: json.dumps(v) if isinstance(v, list)
                else str(v) if isinstance(v, float) and not math.isfinite(v) else v
                for k, v in row.items()
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--models", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output-root", type=Path, default=Path("adaptive_experiments/runs"))
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    dtype = torch.float32 if args.device == "cuda" else torch.float64
    torch.set_num_threads(1)
    inputs = make_inputs(dtype)
    payload = (json.dumps(inputs, indent=2, allow_nan=False) + "\n").encode("utf-8")
    directory = create_run_directory(args.output_root, f"frozen-smoke-{args.device}")
    project = Path(__file__).resolve().parents[1]
    tracked_sources = ("adaptive_experiments/run_frozen.py", "adaptive_experiments/production.py",
                       "adaptive_experiments/fidelity.py", "adaptive_experiments/reference.py",
                       "adaptive_experiments/checkpoints.py", "adaptive_experiments/validate_reference.py",
                       "ofmsrc/inverse.py", "ofmsrc/model_tools.py")
    git = ["git", "-c", f"safe.directory={project.as_posix()}", "rev-parse", "HEAD"]
    samples, work, references, checkpoints = smoke(args.models, inputs, device, dtype)
    config = {
        "git_commit": subprocess.check_output(git, cwd=project, text=True).strip(),
        "source_sha256": {p: sha256((project / p).read_bytes()).hexdigest() for p in tracked_sources},
        "inputs_sha256": sha256(payload).hexdigest(), "checkpoints": checkpoints,
        "seed": SEED, "platform": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "device": args.device, "dtype": str(dtype), "cpu_threads": 1,
        "cuda_build": torch.version.cuda, "gpu": torch.cuda.get_device_name(device) if args.device == "cuda" else None,
        "reference_options": vars(ReferenceOptions()), "eps": EPS, "gradient_norm_floor": GRADIENT_NORM_FLOOR,
        "lbfgs_gradient_tol": production.LBFGS_TOLERANCE, "lbfgs_wrapper_cap": production.LBFGS_CAP,
        "retry_displacement": production.RETRY_DISPLACEMENT, "nesterov_velocity_tol": production.VELOCITY_TOLERANCE,
        "nesterov_cap": production.NESTEROV_CAP, "nesterov_probe_count_before_origin": production.PROBE_COUNT,
        "hessian_chunk": production.HESSIAN_CHUNK, "reference_device": "cpu", "reference_dtype": "torch.float64",
        "diagnostic_device": "cpu", "diagnostic_dtype": "torch.float64",
    }
    (directory / "inputs.json").write_bytes(payload)
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for name, rows in (("samples", samples), ("batches", work), ("references", references)):
        write_csv(directory / f"{name}.csv", rows)
    print(f"{len(samples)} sample rows, {len(work)} solver calls, {len(references)} references in {directory}")


if __name__ == "__main__":
    main()
