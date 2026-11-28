"""Small paired development and historical smoke runs for selective refinement."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import torch

from .accuracy_policy import AccuracyPolicy
from .checkpoints import load_gaussian_checkpoint, reconstruct_gaussian_checkpoint
from .output import create_run_directory
from .production import ProductionSolve, solve_production
from .run_baseline import materialize
from .run_frozen import evaluate_batch, reference_cache, write_csv
from .selective import RefinementBudget, initial_solve, selective_solve, timed
from .spike_replay import CAPTURES, file_digest_from_path, load_capture

POLICIES = (AccuracyPolicy("fixed", .001), AccuracyPolicy("time_scaled", .1))
BUDGET = RefinementBudget(2, 2, 70, 12000)
SMOKE_SEED = 9201
HISTORICAL_RUN = Path("adaptive_experiments/runs/spike-replay-1f30445c1ccd4c6dbcc2dc3cafd1e2ac")


def arms(checkpoint, xt, t):
    baseline = "mlp-retry" if checkpoint.amortizer is not None else "retry"
    yield baseline, lambda: solve_production(checkpoint, baseline, xt, t)
    yield "tight_fixed", lambda: initial_solve(checkpoint, xt, t, tolerance=.001, cap=12)
    for policy in POLICIES:
        for whole in (False, True):
            name = f"{'whole' if whole else 'selective'}_{policy.kind}"
            yield name, lambda p=policy, w=whole: selective_solve(checkpoint, xt, t, p, BUDGET, whole_batch=w)
    yield "nesterov", lambda: solve_production(checkpoint, "nesterov", xt, t)


def score_case(directory, checkpoint, inputs, cases, device, dtype, deadline):
    directory.mkdir(exist_ok=False)
    (directory / "inputs.json").write_text(json.dumps(inputs, indent=2), encoding="utf8")
    model = deepcopy(checkpoint.model).cpu().double()
    gradient_model = deepcopy(model).requires_grad_(True)
    selected_ids = {sample for _, _, scores in cases for sample in scores}
    ref_start = perf_counter()
    reference = reference_cache(model, gradient_model, [row for row in inputs if row["sample_id"] in selected_ids])
    write_csv(directory / "references.csv", [entry[3] for entry in reference.values()])
    reference_seconds = perf_counter() - ref_start
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for layout, ids, scores in cases:
        group = [inputs[i] for i in ids]
        score_group = [inputs[i] for i in scores]
        xt = torch.tensor([row["xt"] for row in group], device=device, dtype=dtype)
        t = torch.tensor([row["t"] for row in group], device=device, dtype=dtype)
        positions = {sample: i for i, sample in enumerate(ids)}
        indices = [positions[i] for i in scores]
        for name, call in arms(checkpoint, xt, t):
            if perf_counter() >= deadline:
                raise TimeoutError("Smoke budget elapsed before solver dispatch")
            solution, elapsed = timed(device, call)
            work = solution.work
            work.setdefault("end_to_end_seconds", elapsed)
            subset = ProductionSolve(
                solution.initial[indices], None if solution.z is None else solution.z[indices],
                [solution.row_status[i] for i in indices],
                ({"nesterov_updates_per_row": [work["nesterov_updates_per_row"][i] for i in indices]}
                 if "nesterov_updates_per_row" in work else {}),
            )
            measured = perf_counter()
            rows, aggregate = evaluate_batch(model, gradient_model, name, score_group, subset, reference)
            if len(indices) != len(ids):
                aggregate["gradient_scope"] = "selected_" + aggregate["gradient_scope"]
            if "initial_coordinates" in work:
                for i, row in zip(indices, rows):
                    ref = reference[row["sample_id"]][0]
                    initial = torch.tensor(work["initial_coordinates"][i], dtype=torch.float64)
                    row.update(first_solution_error_l2=(initial - ref.z).norm().item()
                               if ref.accepted and initial.isfinite().all() else None,
                               first_residual_l2=work["initial_residual"][i],
                               first_status=work["initial_status"][i], target_residual=work["target"][i],
                               policy_accepted=work["accepted"][i])
            for row in rows:
                for source, label, gate in (("solution_error_l2", "inverse_gate", .01),
                                            ("gradient_relative_l2", "gradient_gate", .01)):
                    row[label] = row[source] <= gate if source in row and row[source] is not None else None
            (directory / f"{layout}-{name}-work.json").write_text(
                json.dumps(work | aggregate | dict(diagnostic_seconds=perf_counter() - measured,
                           solved_rows=len(ids), scored_rows=len(scores)), indent=2), encoding="utf8")
            write_csv(directory / f"{layout}-{name}-samples.csv", rows)
            if work.get("error") and not (name == "nesterov" and layout == "exact_one"):
                raise RuntimeError(work["error"])
    memory = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None
    (directory / "timings.json").write_text(
        json.dumps(dict(reference_and_diagnostic_seconds=reference_seconds, peak_reserved_bytes=memory)),
        encoding="utf8")


def frozen(root, deadline):
    for device_name, dtype in (("cpu", torch.float64), ("cuda", torch.float32)):
        if device_name == "cuda" and not torch.cuda.is_available():
            print("CUDA unavailable", flush=True)
            continue
        device = torch.device(device_name)
        rows = materialize((SMOKE_SEED,), 4, dtype)
        groups = [(key, [r["sample_id"] for r in rows if r["cohort"] == key])
                  for key in dict.fromkeys(r["cohort"] for r in rows)]
        for name in ("plain", "mlp-retry"):
            print(device_name, name, flush=True)
            path = Path(f"cc_experiments/results/{name}/seed_42/model.pt")
            checkpoint = load_gaussian_checkpoint(path, device=device, dtype=dtype)
            directory = root / f"{device_name}-{name}"
            score_case(directory, checkpoint, rows, [(k, ids, ids) for k, ids in groups], device, dtype, deadline)
            (directory / "checkpoint.json").write_text(json.dumps(dict(path=str(path), sha256=file_digest_from_path(path),
                iteration=checkpoint.next_iteration, device=device_name, dtype=str(dtype))), encoding="utf8")


def historical(root, deadline):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name, iteration in CAPTURES.items():
        print("historical", name, flush=True)
        path = Path(f"cc_experiments/results/{name}/seed_42/spikes/iter_{iteration:06d}.pt")
        event = load_capture(path)
        digest = file_digest_from_path(path)
        previous = json.loads((HISTORICAL_RUN / name / "config.json").read_text(encoding="utf8"))
        if previous["sha256"] != digest:
            raise ValueError("Capture hash differs from historical replay")
        batch = event["batch"]
        rows = [dict(sample_id=i, cohort="historical", t=float(batch["t"][i]),
                     x0=batch["X0"][i].tolist(), x1=batch["X1"][i].tolist(), xt=batch["Xt"][i].tolist())
                for i in range(len(batch["t"]))]
        if rows != json.loads((HISTORICAL_RUN / name / "inputs.json").read_text(encoding="utf8")):
            raise ValueError("Represented historical inputs differ")
        selected = previous["selected"][:8]
        cases = [("subset", selected, selected)]
        if name == "plain" and device.type == "cuda":
            cases.append(("full", list(range(len(rows))), selected))
        checkpoint = reconstruct_gaussian_checkpoint(event["state"], device=device)
        directory = root / f"historical-{name}"
        score_case(directory, checkpoint, rows, cases, device, torch.float32, deadline)
        (directory / "checkpoint.json").write_text(json.dumps(dict(path=str(path), sha256=digest,
             iteration=iteration, previous_replay=str(HISTORICAL_RUN), device=str(device), dtype="torch.float32",
             scored_ids=selected)), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("frozen", "historical", "both"), default="both")
    args = parser.parse_args()
    started = perf_counter()
    deadline = started + 1800
    torch.set_num_threads(1)
    root = create_run_directory(Path("adaptive_experiments/runs"), "selective-smoke")
    print(root, flush=True)
    git_root = Path.cwd().as_posix()
    revision = subprocess.check_output(["git", "-c", f"safe.directory={git_root}", "rev-parse", "HEAD"], text=True).strip()
    source = ["accuracy_policy.py", "selective.py", "run_selective.py", "production.py", "fidelity.py", "reference.py"]
    metadata = dict(profile=args.profile, seed=SMOKE_SEED, budget=asdict(BUDGET), revision=revision,
                    policies=[asdict(p) for p in POLICIES], python=platform.python_version(), torch=torch.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                    source_sha256={name: file_digest_from_path(Path(__file__).with_name(name)) for name in source})
    (root / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    status = {"status": "complete"}
    try:
        if args.profile in {"frozen", "both"}:
            frozen(root, deadline)
        if args.profile in {"historical", "both"}:
            historical(root, deadline)
    except BaseException as exc:
        status.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        status["elapsed_seconds"] = perf_counter() - started
        (root / "status.json").write_text(json.dumps(status, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
