"""Run paired CPU float64 OFM inverse benchmarks."""

import argparse
import csv
import hashlib
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import sys

import torch

from .metrics import VELOCITY_EPSILON, problem_metrics, solution_metrics
from .output import create_run_directory
from .quadratic import inner_hessian, make_problem, reference_solution
from .solvers import CHANGE_TOLERANCE, METHODS, OPTIMIZER_MAX_EVAL, OPTIMIZER_MAX_ITER, solve


def design(preset):
    if preset == "smoke":
        return {"main": {
            "times": [0, 0.5, 0.999], "dimensions": [2, 10], "conditions": [1, 1000],
            "min_curvatures": [0.01], "seeds": [42], "tolerances": [1e-4],
        }}
    return {
        "main": {
            "times": [0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999],
            "dimensions": [2, 10, 32], "conditions": [1, 10, 100, 1000],
            "min_curvatures": [0.01], "seeds": [42, 43, 44],
            "tolerances": [1e-2, 1e-4, 1e-6],
        },
        "scale": {
            "times": [0.5, 0.99, 0.999], "dimensions": [10], "conditions": [100],
            "min_curvatures": [0.001, 0.01, 0.1], "seeds": [42, 43, 44],
            "tolerances": [1e-4, 1e-6],
        },
    }


def run(designs, rotated, cap):
    for cohort, grid in designs.items():
        for dimension, seed, condition, scale in product(
            grid["dimensions"], grid["seeds"], grid["conditions"], grid["min_curvatures"]
        ):
            model, rhs = make_problem(dimension, seed, condition, scale, rotated)
            for t in grid["times"]:
                hessian = inner_hessian(model.matrix, t)
                reference = reference_solution(hessian, rhs, t)
                problem = problem_metrics(hessian, rhs, reference, t)
                for index, tolerance in enumerate(grid["tolerances"]):
                    # Alternate which method runs first to reduce ordering effects.
                    methods = list(METHODS)
                    if (seed + index) % 2:
                        methods.reverse()
                    for method in methods:
                        z, work = solve(model, rhs, t, method, tolerance, cap)
                        metrics = solution_metrics(
                            hessian, rhs, reference, z, t, problem["hessian_min_eigenvalue"], tolerance
                        )
                        yield {
                            "cohort": cohort, "dimension": dimension, "seed": seed, "time": t,
                            "potential_condition": condition, "potential_min_curvature": scale,
                            "method": method, "gradient_tolerance": tolerance, **problem, **work, **metrics,
                        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("smoke", "baseline"), default="smoke")
    parser.add_argument("--output-root", type=Path, default=Path("adaptive_experiments/runs"))
    parser.add_argument("--diagonal", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    grids = design(args.preset)
    cap = 10
    rotated = not args.diagonal
    root = Path(__file__).resolve().parents[1]
    git = ["git", "-c", f"safe.directory={root.as_posix()}", "--no-optional-locks"]
    inputs = [*Path(__file__).parent.glob("*.py"), root / "ofmsrc" / "inverse.py"]
    config = {
        "preset": args.preset, "cohorts": grids, "rotated": rotated, "wrapper_cap": cap,
        "methods": METHODS, "optimizer_max_iter_per_call": OPTIMIZER_MAX_ITER,
        "optimizer_max_eval_per_call": OPTIMIZER_MAX_EVAL, "optimizer_lr": 1.0,
        "optimizer_history_size": 100, "change_tolerance": CHANGE_TOLERANCE,
        "velocity_epsilon": VELOCITY_EPSILON, "batch_size": 1,
        "initial_guess": "Xt", "rhs": "seeded unit-normalized Gaussian fixed across times",
        "trace": True, "device": "cpu", "dtype": "torch.float64", "cpu_threads": 1,
        "interop_threads": 1, "platform": platform.platform(), "processor": platform.processor(),
        "python": sys.version, "torch": torch.__version__,
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "matplotlib", "scipy")},
        "git_commit": subprocess.check_output([*git, "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "source_sha256": {
            path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(inputs)
        },
    }
    output = create_run_directory(args.output_root, args.preset)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    model, rhs = make_problem(2, 1, 10, 0.01)
    for method in METHODS:
        solve(model, rhs, 0.5, method, 1e-4, cap)
    rows = list(run(grids, rotated, cap))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "measurements.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows in {output}")


if __name__ == "__main__":
    main()
