"""Protected replay of pre-update Gaussian spike captures."""
import argparse
from copy import deepcopy
from hashlib import file_digest
import json
from pathlib import Path
import pickle
import math
import platform
import subprocess
from time import perf_counter

import torch

from ofmsrc.ihv import BruteforceIHVParams, ofm_ihv_bruteforce

from . import production
from .checkpoints import reconstruct_gaussian_checkpoint
from .fidelity import EPS
from .output import create_run_directory
from .run_frozen import evaluate_batch, reference_cache, write_csv

CAPTURES = {"plain": 16468, "mlp": 16469, "retry": 28821}


def file_digest_from_path(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load_capture(path):
    event = torch.load(path, map_location="cpu", weights_only=True)
    batch = event["batch"]
    n = batch["Xt"].shape[0]
    for name, value in {**batch, "z": event["z"]}.items():
        if value.shape != ((n,) if name == "t" else (n, 2)) or value.dtype != torch.float32:
            raise ValueError(f"Invalid historical tensor {name}")
    if not all(torch.isfinite(batch[k]).all() for k in ("X0", "X1", "Xt", "t")):
        raise ValueError("Nonfinite production input")
    if not ((batch["t"] >= 0) & (batch["t"] <= 1)).all():
        raise ValueError("Time outside [0, 1]")
    return event


def select_rows(t, residual, displacement, loss, z, count):
    """Select extremes and evenly spaced controls using archive diagnostics only."""
    bad = (~z.isfinite().all(dim=1)).nonzero().flatten().tolist()
    rankings = [torch.argsort(v.nan_to_num(nan=torch.inf), descending=True, stable=True).tolist()
                for v in (residual, displacement, loss, t, -t)]
    rankings.append(torch.linspace(0, len(t) - 1, len(t)).long().tolist()[::max(1, len(t) // 8)])
    ordered = list(dict.fromkeys(bad + [i for group in zip(*rankings) for i in group]))
    return ordered[:count]


def assessments(rows):
    table = []
    for criterion, thresholds in (("displacement", [25.]), ("residual_l2", [.001, .01, .1]),
                                  ("velocity_bound", [.01, .1, 1.])):
        for threshold in thresholds:
            for target, gate in (("solution_error_l2", .01), ("gradient_relative_l2", .01)):
                counts = dict(tp=0, fp=0, tn=0, fn=0, unavailable=0)
                for row in rows:
                    score = row.get({"displacement": "displacement_l2", "residual_l2": "residual_l2",
                                     "velocity_bound": "velocity_bound"}[criterion])
                    error = row.get(target)
                    if (not row["reference_accepted"] or score is None or error is None
                            or not math.isfinite(score) or not math.isfinite(error)):
                        counts["unavailable"] += 1
                        continue
                    counts[{(True, True): "tp", (True, False): "fp", (False, True): "fn",
                            (False, False): "tn"}[score > threshold, error > gate]] += 1
                table.append(dict(criterion=criterion, threshold=threshold, target=target, gate=gate, **counts))
    return table


def replay(path, directory, device, pilot, deadline):
    directory.mkdir(exist_ok=False)
    digest = file_digest_from_path(path)
    try:
        event = load_capture(path)
    except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, ValueError, KeyError) as exc:
        (directory / "load-error.json").write_text(json.dumps({"path": path.as_posix(), "sha256": digest,
            "error": f"{type(exc).__name__}: {exc}"}, indent=2), encoding="utf8")
        return
    state, batch, archived = (event[k] for k in ("state", "batch", "z"))
    config = state["config"]
    if (config["batch_size"] != len(batch["t"]) or config["tolerance"] != production.LBFGS_TOLERANCE
            or config["retry_displacement"] != production.RETRY_DISPLACEMENT):
        raise ValueError("Capture settings differ from the production adapter")
    checkpoint = reconstruct_gaussian_checkpoint(state, device=device)
    model = deepcopy(checkpoint.model).cpu().double()
    gradient_model = deepcopy(model).requires_grad_(True)
    xt, t = (batch[k].to(device) for k in ("Xt", "t"))
    x0 = batch["X0"].to(device)
    saved = archived.to(device)
    production.synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    obs = event["solver"]["norms"].flatten().cpu()
    with torch.enable_grad():
        push = checkpoint.model.push(saved.detach().requires_grad_()).detach()
    residual = ((1 - t[:, None]) * saved + t[:, None] * push - xt).norm(dim=1).cpu()
    loss = (2 * (x0 - saved) / (t[:, None] + EPS)).square().sum(dim=1).cpu()
    proxy_loss = None
    if saved.isfinite().all():
        v = 2 * (x0 - saved) / (t[:, None] + EPS)
        chunk = config["hessian_chunk"]
        ihv = torch.cat([ofm_ihv_bruteforce(checkpoint.model, zz, vv, tt, BruteforceIHVParams())
                         for zz, vv, tt in zip(saved.split(chunk), v.split(chunk), t.split(chunk))])
        proxy_loss = (ihv * push).sum(1).mean().item()
    displacement = (saved - xt).norm(dim=1).cpu()
    expected_xt = (1 - t[:, None]) * x0 + t[:, None] * batch["X1"].to(device)
    initial = checkpoint.initial_guess(xt, t).detach()
    saved_initial = event["z_init"]
    selected = select_rows(t.cpu(), obs, displacement, loss, archived, 6 if pilot else 24)
    inputs = [dict(sample_id=i, cohort="historical", t=float(batch["t"][i]),
                   x0=batch["X0"][i].tolist(), x1=batch["X1"][i].tolist(), xt=batch["Xt"][i].tolist())
              for i in range(len(t))]
    meta = dict(path=path.as_posix(), sha256=digest, state_fields=list(state), capture_fields=list(event),
                solver_fields=list(event["solver"]), config=config, iteration=state["next_iteration"],
                archived_metrics=event["metrics"], ratio=event["ratio"], baseline=event["baseline"],
                dtype=str(t.dtype), device=str(device), torch=torch.__version__, selected=selected,
                recomputed_proxy_loss=proxy_loss, recomputed_loss=loss.mean().item(), residual_max=residual.max().item(),
                residual_max_difference=(obs - residual).abs().max().item(),
                interpolation_max_difference=(expected_xt - xt).abs().max().item(),
                initial_max_difference=None if saved_initial is None else (saved_initial.to(device) - initial).abs().max().item())
    for name, contents in (("config", meta), ("inputs", inputs)):
        (directory / f"{name}.json").write_text(json.dumps(contents, indent=2, default=str), encoding="utf8")
    write_csv(directory / "archive.csv", [
        dict(sample_id=i, t=float(batch["t"][i]), archived_z=archived[i].tolist(),
             initial=(initial[i] if saved_initial is None else saved_initial[i]).tolist(),
             saved_residual=float(obs[i]), residual_l2=float(residual[i]),
             displacement_l2=float(displacement[i]), loss=float(loss[i]))
        for i in range(len(t))
    ])
    group = [inputs[i] for i in selected]
    started = perf_counter()
    refs = reference_cache(model, gradient_model, group)
    write_csv(directory / "references.csv", [entry[3] for entry in refs.values()])
    timings = {"reference_with_diagnostics_seconds": perf_counter() - started}
    methods = [m for m in production.METHODS if checkpoint.amortizer is not None or m not in production.AMORTIZED]
    from .production import ProductionSolve
    historical = ProductionSolve(initial if saved_initial is None else saved_initial.to(device), saved,
                                 ["historical"] * len(t), {})
    index = torch.tensor(selected, device=device)
    for layout, tx, tt in (("full", xt, t), ("subset", xt[index], t[index])):
        results = {}
        for method in (["historical"] if layout == "full" else []) + methods:
            if perf_counter() >= deadline:
                raise TimeoutError("Replay budget reached between production calls")
            if pilot and method not in {"historical", config["method"], "nesterov"}:
                continue
            sol = historical if method == "historical" else production.solve_production(checkpoint, method, tx, tt)
            results[method] = sol
            coords = sol.z if layout == "subset" or sol.z is None else sol.z[index]
            subset = sol if layout == "subset" else ProductionSolve(
                sol.initial[index], coords, [sol.row_status[i] for i in selected],
                {**sol.work, **({"nesterov_updates_per_row": [sol.work["nesterov_updates_per_row"][i] for i in selected]}
                                 if "nesterov_updates_per_row" in sol.work else {})})
            tic = perf_counter()
            rows, aggregate = evaluate_batch(model, gradient_model, method, group, subset, refs)
            for j, row in enumerate(rows):
                zr = coords[j].cpu() if coords is not None else None
                row["loss"] = None if zr is None else (2 * (batch["X0"][selected[j]] - zr) /
                                                        (row["t"] + EPS)).square().sum().item()
                bound = row.get("solution_error_bound")
                row["velocity_bound"] = 2 * bound / (row["t"] + EPS) if bound is not None else None
            if layout == "full":
                aggregate["gradient_scope"] = "selected_" + aggregate["gradient_scope"]
            work = {**sol.work, **aggregate, "diagnostic_seconds": perf_counter() - tic, "rows": len(tt)}
            if sol.z is not None:
                bx0 = x0 if layout == "full" else x0[index]
                work.update(loss=(2 * (bx0 - sol.z) / (tt[:, None] + EPS)).square().sum(1).mean().item(),
                            finite_rows=int(sol.z.isfinite().all(1).sum().item()),
                            max_archived_z_difference=(sol.z - saved).abs().max().item() if layout == "full" else None)
                write_csv(directory / f"{layout}-{method}-coordinates.csv", [
                    dict(sample_id=i if layout == "full" else selected[i], z=zv, initial=iv, status=status)
                    for i, (zv, iv, status) in enumerate(zip(sol.z.tolist(), sol.initial.tolist(), sol.row_status))
                ])
            write_csv(directory / f"{layout}-{method}-diagnostics.csv", rows)
            write_csv(directory / f"{layout}-{method}-assessment.csv", assessments(rows))
            (directory / f"{layout}-{method}-work.json").write_text(json.dumps(work, indent=2), encoding="utf8")
        for retry, first in (("retry", "plain"), ("mlp-retry", "mlp")):
            if retry in results and first in results and results[first].z is not None:
                before = results[first].z
                distances = (before - tx).norm(dim=1).cpu()
                write_csv(directory / f"{layout}-{retry}-triggers.csv", [
                    dict(sample_id=i if layout == "full" else selected[i], displacement=float(distance),
                         triggered=bool(not distance.isfinite() or distance > production.RETRY_DISPLACEMENT))
                    for i, distance in enumerate(distances)])
    if device.type == "cuda":
        timings["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(device)
        timings["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
    (directory / "timings.json").write_text(json.dumps(timings, indent=2), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--budget-seconds", type=float)
    args = parser.parse_args()
    budget = args.budget_seconds if args.budget_seconds is not None else (300 if args.pilot else 1500)
    if not 0 < budget <= 1800:
        parser.error("Budget must be positive and at most 1,800 seconds")
    started = perf_counter()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    directory = create_run_directory(Path("adaptive_experiments/runs"), "spike-pilot" if args.pilot else "spike-replay")
    print(directory, flush=True)
    root = Path.cwd()
    git = ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"]
    provenance = dict(commit=subprocess.check_output(git, text=True).strip(), python=platform.python_version(),
                      platform=platform.platform(), torch=torch.__version__, cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                      profile="pilot" if args.pilot else "replay", budget_seconds=budget,
                      production={k: getattr(production, k) for k in (
                          "LBFGS_TOLERANCE", "LBFGS_CAP", "RETRY_DISPLACEMENT",
                          "NESTEROV_CAP", "VELOCITY_TOLERANCE", "PROBE_COUNT")},
                      source_sha256={str(p): file_digest_from_path(p) for p in (
                          Path(__file__), Path("adaptive_experiments/production.py"), Path("ofmsrc/inverse.py"))})
    (directory / "environment.json").write_text(json.dumps(provenance, indent=2), encoding="utf8")
    deadline = started + budget
    status = {}
    try:
        for name, iteration in CAPTURES.items():
            print(name, flush=True)
            replay(Path(f"cc_experiments/results/{name}/seed_42/spikes/iter_{iteration:06d}.pt"),
                   directory / name, device, args.pilot, deadline)
        status["status"] = "complete"
    except BaseException as exc:
        status.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        status["elapsed_seconds"] = perf_counter() - started
        (directory / "status.json").write_text(json.dumps(status, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
