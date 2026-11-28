"""Small CPU reference validation on published Gaussian checkpoints."""

import argparse
import csv
from dataclasses import asdict
from hashlib import file_digest, sha256
from itertools import product
import json
import math
from pathlib import Path
import platform
import subprocess

import scipy
from scipy.optimize import minimize, root as find_root
import torch

from .checkpoints import load_gaussian_checkpoint
from .output import create_run_directory
from .reference import ReferenceOptions, solve_reference

DEFAULT_MODELS = Path("cc_experiments/results")
METHODS = ("plain", "mlp-retry")
STRESS_TIMES = (0.0, 1e-9, 1e-5, 0.01, 0.99, 1 - 1e-6, 1 - 1e-10, 1.0)
SEED = 8191
FULL_RANGE_COUNT = 8


def scipy_crosscheck(model, xt, t, initial, *, method="trust-exact"):
    """Cross-check direct objective derivatives through a separate SciPy algorithm."""
    def objective(z):
        return t * model(z[None, :]).reshape(()) + (1 - t) * z.square().sum() / 2 - xt @ z

    def value_and_gradient(array):
        z = torch.from_numpy(array).requires_grad_()
        value = objective(z)
        grad, = torch.autograd.grad(value, z)
        return value.item(), grad.detach().numpy()

    def hessian(array):
        return torch.autograd.functional.hessian(objective, torch.from_numpy(array)).detach().numpy()

    if method == "hybr":
        result = find_root(lambda x: value_and_gradient(x)[1], initial.detach().numpy(),
                           jac=hessian, method=method, options={"xtol": 1e-11, "maxfev": 200})
    else:
        result = minimize(value_and_gradient, initial.detach().numpy(), jac=True, hess=hessian,
                          method=method, options={"gtol": 1e-12, "maxiter": 100})
    _, gradient = value_and_gradient(result.x)
    return torch.from_numpy(result.x), {
        "success": bool(result.success), "status": int(result.status),
        "message": str(result.message), "residual_l2": float(torch.from_numpy(gradient).norm()),
        "iterations": result.get("nit"), "function_evaluations": int(result.nfev),
        "hessian_evaluations": result.get("nhev", result.get("njev")),
    }


def problems():
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    count = FULL_RANGE_COUNT + 2
    x0 = torch.randn(count, 2, generator=generator, dtype=torch.float64)
    components = torch.randint(0, 8, (count,), generator=generator)
    angles = components.to(torch.float64) * (math.pi / 4)
    x1 = 3 * torch.column_stack((angles.cos(), angles.sin()))
    x1 += 0.4 * torch.randn(count, 2, generator=generator, dtype=torch.float64)
    times = torch.rand(FULL_RANGE_COUNT, generator=generator, dtype=torch.float64).tolist()
    cases = [("full_range", i, t) for i, t in enumerate(times)]
    cases.extend(("endpoint_stress", i, t) for i, t in product(range(FULL_RANGE_COUNT, count), STRESS_TIMES))
    return [
        {"case_id": j, "cohort": cohort, "pair_id": i, "t": t, "x0": x0[i].tolist(),
         "x1": x1[i].tolist(), "xt": ((1 - t) * x0[i] + t * x1[i]).tolist()}
        for j, (cohort, i, t) in enumerate(cases)
    ]


def measure(checkpoint, method, cases, options):
    for case in cases:
        xt = torch.tensor(case["xt"], dtype=torch.float64)
        t = case["t"]
        starts = {"xt": xt, "zero": torch.zeros_like(xt)}
        if checkpoint.amortizer is not None:
            starts["mlp"] = checkpoint.initial_guess(xt[None, :], xt.new_tensor([t]))[0]
        xt_result = None
        for name, initial in starts.items():
            result = solve_reference(checkpoint.model, xt, t, initial=initial, options=options)
            if xt_result is None:
                xt_result = result
            discrepancy = (result.z - xt_result.z).norm().item()
            row = {
                "method": method, "case_id": case["case_id"], "cohort": case["cohort"],
                "t": t, "initialization": name, "initial": json.dumps(initial.tolist()),
                **{key: value for key, value in vars(result).items() if key not in {"z", "trace"}},
                "z": json.dumps(result.z.tolist()), "accepted": result.accepted,
                "distance_from_xt_solution": discrepancy,
                "both_accepted": result.accepted and xt_result.accepted,
            }
            if name == "xt" and (case["case_id"] == 0 or (case["pair_id"] == FULL_RANGE_COUNT and t == .99)):
                for scipy_method, prefix in (("trust-exact", "scipy_trust"), ("hybr", "scipy_root")):
                    scipy_z, stats = scipy_crosscheck(
                        checkpoint.model, xt, t, torch.zeros_like(xt), method=scipy_method
                    )
                    stats["distance"] = (result.z - scipy_z).norm().item()
                    row.update({f"{prefix}_{key}": value for key, value in stats.items()})
            yield row, result.trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--output-root", type=Path, default=Path("adaptive_experiments/runs"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    options = ReferenceOptions()
    cases = problems()
    input_bytes = (json.dumps(cases, indent=2, allow_nan=False) + "\n").encode("utf-8")
    directory = create_run_directory(args.output_root, "reference")
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    config = {
        "seed": SEED, "cpu_threads": 1, "device": "cpu", "dtype": "float64",
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "scipy": scipy.__version__, "git_commit": commit,
        "options": asdict(options), "models": {}, "source_sha256": {},
        "inputs_sha256": sha256(input_bytes).hexdigest(),
        "scipy_crosschecks": {
            "trust-exact": {"gtol": 1e-12, "maxiter": 100},
            "hybr": {"xtol": 1e-11, "maxfev": 200},
        },
        "cohorts": {"full_range_rows": FULL_RANGE_COUNT, "stress_pairs": 2, "stress_times": STRESS_TIMES},
    }
    for name in ("reference.py", "validate_reference.py", "checkpoints.py"):
        source = Path(__file__).with_name(name)
        with source.open("rb") as stream:
            config["source_sha256"][name] = file_digest(stream, "sha256").hexdigest()

    rows, histories = [], []
    for method in METHODS:
        path = args.models / method / "seed_42" / "model.pt"
        checkpoint = load_gaussian_checkpoint(path, dtype=torch.float64)
        with path.open("rb") as stream:
            config["models"][method] = {
                "path": path.as_posix(), "sha256": file_digest(stream, "sha256").hexdigest(),
                "saved_updates": checkpoint.next_iteration,
            }
        for row, history in measure(checkpoint, method, cases, options):
            histories.append({key: row[key] for key in ("method", "case_id", "initialization")} | {"steps": history})
            rows.append(row)

    (directory / "inputs.json").write_bytes(input_bytes)
    for name, payload in (("config.json", config), ("traces.json", histories)):
        (directory / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (directory / "measurements.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} reference rows in {directory}")


if __name__ == "__main__":
    main()
