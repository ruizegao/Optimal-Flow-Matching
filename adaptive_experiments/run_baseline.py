"""Budgeted deterministic pilot and baseline using the frozen comparison framework."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import torch

from . import production, run_frozen
from .fidelity import EPS, GRADIENT_NORM_FLOOR
from .output import create_run_directory
from .reference import ReferenceOptions

DEVELOPMENT_SEEDS = (9101, 9102, 9103)
CPU_SEED = 9110
STRESS_SEED = 9190
STRESS_TIMES = (0.0, 1e-9, 0.99, 1 - 2**-24, 1.0)
TIME_BINS = (0, 0.1, 0.5, 0.9, 0.99, 1.0)


def design(profile):
    cuda_seeds = DEVELOPMENT_SEEDS[:1] if profile == "pilot" else DEVELOPMENT_SEEDS
    specs = [("cuda", cuda_seeds, 8, (1, 4, 8))]
    if profile == "baseline":
        specs.append(("cpu", (CPU_SEED,), 4, (1, 4)))
    return specs


def materialize(seeds, count, dtype):
    rows = []
    for seed in (*seeds, STRESS_SEED):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        size = 1 if seed == STRESS_SEED else count
        x0 = torch.randn(size, 2, generator=generator, dtype=dtype)
        modes = torch.randint(0, 8, (size,), generator=generator).to(dtype)
        angle = modes * (math.pi / 4)
        x1 = 3 * torch.column_stack((angle.cos(), angle.sin()))
        x1 += 0.4 * torch.randn(size, 2, generator=generator, dtype=dtype)
        times = STRESS_TIMES if seed == STRESS_SEED else torch.rand(size, generator=generator, dtype=dtype).tolist()
        for i, time in enumerate(times):
            index = 0 if seed == STRESS_SEED else i
            t = x0.new_tensor(time)
            xt = (1 - t) * x0[index] + t * x1[index]
            cohort = ("exact_one" if time == 1 else "endpoint_stress") if seed == STRESS_SEED else "full_range"
            time_bin = next((f"[{low:g},{high:g})" for low, high in zip(TIME_BINS, TIME_BINS[1:])
                             if low <= t.item() < high), "exact_one")
            rows.append({"sample_id": len(rows), "seed": seed, "cohort": cohort, "time_bin": time_bin,
                         "requested_time": time, "t": t.item(),
                         "x0": x0[index].tolist(), "x1": x1[index].tolist(), "xt": xt.tolist()})
    return rows


def plan(inputs, sizes):
    partitions = dict.fromkeys((r["cohort"], r["seed"]) for r in inputs)
    for (cohort, seed) in partitions:
        rows = [r for r in inputs if (r["cohort"], r["seed"]) == (cohort, seed)]
        for size in sizes:
            if size <= len(rows):
                for start in range(0, len(rows), size):
                    yield f"batch_{size}", cohort, rows[start:start + size]


def run_device(directory, device_name, seeds, count, sizes, deadline):
    device = torch.device(device_name)
    dtype = torch.float32 if device_name == "cuda" else torch.float64
    inputs = materialize(seeds, count, dtype)
    payload = (json.dumps(inputs, indent=2) + "\n").encode()
    directory.mkdir(exist_ok=False)
    (directory / "inputs.json").write_bytes(payload)
    root = Path(__file__).resolve().parents[1]
    source_paths = ["adaptive_experiments/" + name for name in (
        "run_baseline.py", "run_frozen.py", "production.py", "fidelity.py", "reference.py", "checkpoints.py", "output.py"
    )] + ["ofmsrc/inverse.py", "ofmsrc/model_tools.py", "ofmsrc/icnn/icnn_cpf.py"]
    git = ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"]
    config = {
        "git_commit": subprocess.check_output(git, cwd=root, text=True).strip(),
        "source_sha256": {name: sha256((root / name).read_bytes()).hexdigest() for name in source_paths},
        "inputs_sha256": sha256(payload).hexdigest(), "sample_seeds": seeds, "sample_count_per_seed": count,
        "stress_seed": STRESS_SEED, "stress_times": STRESS_TIMES, "time_bins": TIME_BINS, "batch_sizes": sizes,
        "python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
        "cuda_build": torch.version.cuda, "device": device_name, "dtype": str(dtype), "cpu_threads": torch.get_num_threads(),
        "checkpoint_paths": {name: str(run_frozen.DEFAULT_ROOT / name / "seed_42" / "model.pt")
                             for name in run_frozen.CHECKPOINT_METHODS},
        "reference_device": "cpu", "reference_dtype": "torch.float64", "reference": asdict(ReferenceOptions()),
        "diagnostic_device": "cpu", "diagnostic_dtype": "torch.float64",
        "eps": EPS, "gradient_norm_floor": GRADIENT_NORM_FLOOR,
        "production": {
            "lbfgs_tolerance": production.LBFGS_TOLERANCE, "lbfgs_cap": production.LBFGS_CAP,
            "retry_displacement": production.RETRY_DISPLACEMENT,
            "nesterov_tolerance": production.VELOCITY_TOLERANCE, "nesterov_cap": production.NESTEROV_CAP,
            "nesterov_probe_count_before_origin": production.PROBE_COUNT, "hessian_chunk": production.HESSIAN_CHUNK,
        },
        "timing": "one warmup per method/checkpoint, solver order rotated by batch, wall clock with CUDA synchronization",
    }
    if device_name == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        torch.cuda.reset_peak_memory_stats(device)
        config.update(gpu=torch.cuda.get_device_name(device), gpu_free_bytes_at_start=free, gpu_total_bytes=total)
    (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    started = perf_counter()
    error = None
    try:
        with (directory / "progress.jsonl").open("x", encoding="utf8") as journal:
            def observe(kind, row):
                journal.write(json.dumps({"kind": kind, "record": row}) + "\n")
                journal.flush()
                if kind == "call":
                    work = row["batch"]
                    expected = work["cohort"] == "exact_one" and work["solver"] == "nesterov"
                    if work["error"] and not expected:
                        raise RuntimeError(f"{work['checkpoint']}/{work['solver']}: {work['error']}")
                if perf_counter() > deadline:
                    raise TimeoutError("Wall-clock budget reached after last recorded event")

            samples, work, references, checkpoints = run_frozen.smoke(
                run_frozen.DEFAULT_ROOT, inputs, device, dtype, batch_plan=lambda xs: plan(xs, sizes),
                observer=observe, warmup=True,
            )
        for name, rows in (("samples", samples), ("batches", work), ("references", references)):
            run_frozen.write_csv(directory / f"{name}.csv", rows)
        config["checkpoints"] = checkpoints
        (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf8")
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        status = {"elapsed_seconds": perf_counter() - started, "status": "complete" if error is None else "interrupted",
                  "error": error}
        if device_name == "cuda":
            status.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
        (directory / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf8")
        print(directory, status, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("pilot", "baseline"), required=True)
    parser.add_argument("--output-root", type=Path, default=Path("adaptive_experiments/runs"))
    parser.add_argument("--budget-seconds", type=float, default=1800)
    args = parser.parse_args()
    if not 0 < args.budget_seconds <= 1800:
        parser.error("Budget must be positive and at most 1,800 seconds")
    deadline = perf_counter() + args.budget_seconds
    if not torch.cuda.is_available():
        parser.error("The feasibility pilot and primary baseline require CUDA")
    torch.set_num_threads(1)
    directory = create_run_directory(args.output_root, f"frozen-{args.profile}")
    print(f"Writing incremental observations to {directory}", flush=True)
    for spec in design(args.profile):
        if perf_counter() >= deadline:
            raise TimeoutError("Budget reached before starting the next device")
        run_device(directory / spec[0], *spec, deadline)


if __name__ == "__main__":
    main()
