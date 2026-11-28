"""Run the locked, staged Gaussian AS-LBFGS experiment."""
import argparse
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from .accuracy_policy import AccuracyPolicy
from .checkpoints import load_gaussian_checkpoint, reconstruct_gaussian_checkpoint
from .output import create_run_directory
from .production import ProductionSolve, solve_production
from .run_baseline import materialize, STRESS_SEED
from .run_frozen import evaluate_batch, reference_cache
from .selective import RefinementBudget, initial_solve, selective_solve, timed
from .spike_replay import file_digest_from_path, load_capture

CONFIG = Path(__file__).with_suffix(".json")
HISTORICAL = Path("adaptive_experiments/runs/spike-replay-1f30445c1ccd4c6dbcc2dc3cafd1e2ac/plain")
CAPTURE = Path("cc_experiments/results/plain/seed_42/spikes/iter_016468.pt")
PILOT_ARMS = ("original", "tight-0.001", "nesterov", "selective-fixed-0.001")


def dump(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2)


def arm_grid(cfg):
    arms = [dict(id="original", family="original"), dict(id="nesterov", family="nesterov"),
            dict(id="v1", family="v1", kind="fixed", threshold=.001)]
    for tolerance in cfg["fixed_lbfgs_tolerances"]:
        arms.append(dict(id=f"tight-{tolerance:g}", family="tight", tolerance=tolerance))
    for kind, key in (("fixed", "fixed_residual_thresholds"), ("time_scaled", "velocity_budgets")):
        for threshold in cfg[key]:
            for allocation in ("selective", "whole"):
                family = f"{allocation}-{kind}"
                arms.append(dict(id=f"{family}-{threshold:g}", family=family, allocation=allocation,
                                 kind=kind, threshold=threshold, first="production"))
    for first in ("cheap", "cheap2"):
        arms.append(dict(id=f"selective-fixed-0.001-{first}", family="selective-fixed",
                         allocation="selective", kind="fixed", threshold=.001, first=first))
    return arms


def dispatch(checkpoint, arm, xt, t, cfg):
    family = arm["family"]
    if family in {"original", "nesterov"}:
        method = "nesterov" if family == "nesterov" else "mlp-retry" if checkpoint.amortizer is not None else (
            "retry" if arm.get("historical_retry") else "plain")
        solution = solve_production(checkpoint, method, xt, t)
        work = solution.work
        if family == "original" and work.get("closure_evaluations") is not None:
            eligible = int((t >= 1e-5).sum())
            work["gradient_calls"] = work["closure_evaluations"] + ((1 + work["retry_count"]) if eligible else 0)
            work["gradient_samples"] = eligible * work["gradient_calls"]
        return solution
    if family == "tight":
        return initial_solve(checkpoint, xt, t, tolerance=arm["tolerance"], cap=10)
    policy = AccuracyPolicy(arm["kind"], arm["threshold"])
    if family == "v1":
        return selective_solve(checkpoint, xt, t, policy, RefinementBudget(2, 2, 70, 12000))
    settings = cfg["first_passes"][arm["first"]]
    budget = RefinementBudget(**cfg["historical_refinement_budget" if arm.get("historical") else "refinement_budget"])
    return selective_solve(checkpoint, xt, t, policy, budget, **settings,
                           whole_batch=arm["allocation"] == "whole", restart=arm.get("restart", "current"))


class Evaluation:
    def __init__(self, directory, cfg, deadline):
        self.directory, self.cfg, self.deadline = directory, cfg, deadline
        self.device, self.dtype = torch.device("cuda"), torch.float32
        self.development = []
        self.refs, self.manifests, self.models = {}, {}, {}
        self.peak_reserved = 0

    def check(self):
        if perf_counter() >= self.deadline:
            raise TimeoutError("90-minute cumulative budget reached between observations")
        reserved = torch.cuda.max_memory_reserved()
        self.peak_reserved = max(self.peak_reserved, reserved)
        if reserved > self.cfg["max_reserved_gpu_bytes"]:
            raise MemoryError("Pilot or experiment exceeded configured GPU reserve limit")

    def record(self, filename, value):
        with (self.directory / filename).open("a", encoding="utf8") as stream:
            stream.write(json.dumps(value) + "\n")

    def models_for(self, name, checkpoint=None):
        if name not in self.models:
            if checkpoint is None:
                path = Path(f"cc_experiments/results/{name}/seed_42/model.pt")
                if file_digest_from_path(path) != self.cfg["checkpoints"][name]:
                    raise ValueError(f"Checkpoint identity mismatch for {name}")
                checkpoint = load_gaussian_checkpoint(path, device=self.device, dtype=self.dtype)
                if checkpoint.next_iteration != self.cfg["checkpoint_step"]:
                    raise ValueError(f"Checkpoint step mismatch for {name}")
            diagnostic = deepcopy(checkpoint.model).cpu().double()
            self.models[name] = checkpoint, diagnostic, deepcopy(diagnostic).requires_grad_(True)
        return self.models[name]

    def manifest(self, seed, count, endpoint=False):
        key = (seed, count, endpoint)
        if key not in self.manifests:
            ordinary_seed = self.cfg["development_seeds"][0] if endpoint else seed
            rows = materialize((ordinary_seed,), count, self.dtype)
            rows = [r for r in rows if (r["seed"] == STRESS_SEED) == endpoint]
            for i, row in enumerate(rows):
                row["sample_id"] = i
            self.manifests[key] = rows
            self.record("inputs.jsonl", dict(seed=seed, cohort="endpoint" if endpoint else "ordinary",
                                            count=count, rows=rows))
        return self.manifests[key]

    def references(self, name, stem, rows, model, gradient_model):
        cache = self.refs.setdefault((name, stem), {})
        def record_ref(row):
            self.check()
            self.record("references.jsonl", dict(checkpoint=name, manifest=stem, **row))
        pending = [r for r in rows if r["sample_id"] not in cache]
        cache.update(reference_cache(model, gradient_model, pending, record_ref))
        return cache

    def run_batch(self, phase, name, seed, group, arms, stem, scored=None, turn=0):
        checkpoint, model, gradient_model = self.models_for(name)
        scored = group if scored is None else scored
        refs = self.references(name, stem, scored, model, gradient_model)
        xt = torch.tensor([r["xt"] for r in group], device=self.device, dtype=self.dtype)
        t = torch.tensor([r["t"] for r in group], device=self.device, dtype=self.dtype)
        ids = {r["sample_id"]: i for i, r in enumerate(group)}
        indices = [ids[r["sample_id"]] for r in scored]
        for i in range(len(arms)):
            self.check()
            arm = arms[(i + turn) % len(arms)]
            sol, elapsed = timed(self.device, lambda: dispatch(checkpoint, arm, xt, t, self.cfg))
            work = sol.work
            work.setdefault("end_to_end_seconds", elapsed)
            row_status = [sol.row_status[j] for j in indices]
            score_work = {}
            if "nesterov_updates_per_row" in work:
                score_work["nesterov_updates_per_row"] = [work["nesterov_updates_per_row"][j] for j in indices]
            started = perf_counter()
            view = ProductionSolve(sol.initial[indices], sol.z[indices] if sol.z is not None else None,
                                   row_status, score_work)
            rows, aggregate = evaluate_batch(model, gradient_model, arm["family"], scored, view, refs)
            if len(scored) != len(group):
                aggregate["gradient_scope"] = "selected_" + aggregate["gradient_scope"]
            if "accepted" in work:
                for j, row in zip(indices, rows):
                    row.update(initial_assessment=work["initial_status"][j],
                               initial_residual_l2=work["initial_residual"][j], policy_accepted=work["accepted"][j])
            finite = None if sol.z is None else sol.z.isfinite().all(dim=1)
            work["nonfinite_or_missing_rows"] = len(group) if finite is None else int((~finite).sum())
            if phase == "historical" and finite is not None:
                def residual_summary():
                    point = sol.z[finite].detach().requires_grad_()
                    with torch.enable_grad():
                        value = checkpoint.model(point)
                        push, = torch.autograd.grad(value.sum(), point)
                    r = (1-t[finite, None].double()) * point.detach().double() + t[finite, None].double() * push.double() - xt[finite].double()
                    norm = r.norm(dim=1)
                    return dict(residual_max=norm.max().item() if len(norm) else None,
                                residual_median=norm.median().item() if len(norm) else None,
                                finite_residuals=int(norm.isfinite().sum()))
                if finite.any():
                    work.update(residual_summary())
            label = dict(phase=phase, checkpoint=name, seed=seed, size=len(group), manifest=stem, arm=arm["id"],
                         family=arm["family"], scored=len(scored))
            work = work | aggregate | dict(diagnostic_seconds=perf_counter() - started)
            result = label | dict(work=work, rows=rows)
            self.record("measurements.jsonl", result)
            if phase == "development":
                self.development.append(result)
            self.check()
            if work.get("error") and not (arm["family"] == "nesterov" and bool((t == 1).any())):
                raise RuntimeError(work["error"])


def summarize_for_selection(records, arm):
    selected = [r for r in records if r["arm"] == arm["id"]]
    batches = [r["work"].get("gradient_relative_l2") for r in selected if r["work"]["gradient_scope"] == "full_batch"]
    batches = [x for x in batches if x is not None and np.isfinite(x)]
    rows = [p.get("gradient_relative_l2") for r in selected for p in r["rows"]]
    rows = [x for x in rows if x is not None and np.isfinite(x)]
    count = sum(r["size"] for r in selected)
    return dict(id=arm["id"], missing=len(selected) - len(batches),
                missing_rows=count-len(rows),
                median=float(np.median(batches)) if batches else float("inf"),
                p90=float(np.quantile(rows, .9)) if rows else float("inf"),
                unresolved=sum(r["work"].get("unresolved", 0) for r in selected) / count,
                work=float(np.median([r["work"]["gradient_samples"] / r["size"] for r in selected])))


def choose(records, arms, cfg):
    scores = {a["id"]: summarize_for_selection(records, a) for a in arms}
    keep = {"original", "nesterov", "v1", "selective-fixed-0.001", "selective-fixed-0.001-cheap"}
    reasons = []
    for family in sorted({a["family"] for a in arms} - {"original", "nesterov", "v1"}):
        candidates = [scores[a["id"]] for a in arms if a["family"] == family]
        for target in cfg["selection_cost_accuracy_targets"]:
            passing = [s for s in candidates if not s["missing"] and not s["missing_rows"] and s["median"] <= target
                       and s["p90"] <= target * cfg["selection_max_row_p90_multiplier"]]
            chosen = min(passing, key=lambda s: (s["work"], s["unresolved"], s["median"], s["id"])) if passing else min(
                candidates, key=lambda s: (s["missing"], s["missing_rows"], s["median"], s["p90"],
                                           s["unresolved"], s["work"], s["id"]))
            keep.add(chosen["id"])
            reasons.append(dict(family=family, target=target, qualified=bool(passing), **chosen))
    # A paired allocation control is forced at the anchor and at selected production-first points.
    for arm in arms:
        if arm["id"] in keep and arm.get("first") == "production":
            other = "whole" if arm["allocation"] == "selective" else "selective"
            keep.add(f"{other}-{arm['kind']}-{arm['threshold']:g}")
    return [a for a in arms if a["id"] in keep], reasons, scores


def ordinary(e, arms):
    cfg = e.cfg
    pilot = [a for a in arms if a["id"] in PILOT_ARMS]
    seed = cfg["pilot_seed"]
    sizes = cfg["batch_sizes"]
    count = max(sizes)
    started = perf_counter()
    for name in cfg["checkpoints"]:
        checkpoint, _, _ = e.models_for(name)
        x = torch.zeros((2, 2), device=e.device)
        t = torch.full((2,), .25, device=e.device)
        for arm in pilot:
            dispatch(checkpoint, arm, x, t, cfg)
        e.run_batch("development", name, seed, e.manifest(seed, count)[:8], pilot, str(seed))
    pilot_s = perf_counter() - started
    per_row = sum((r["work"]["diagnostic_seconds"] + r["work"]["end_to_end_seconds"])
                  for r in e.development) / sum(r["size"] for r in e.development)
    projected_core = per_row * sum(sizes) * len(cfg["checkpoints"]) * (
        len(arms) * len(cfg["development_seeds"]) + 16 * len(cfg["heldout_seeds"]))
    # The optional layout is secondary. Reserve the budget for all primary pairs and stress.
    dump(e.directory / "pilot.json", dict(seconds=pilot_s, per_arm_row_seconds=per_row,
         projected_core_seconds_excluding_remaining_references=projected_core, peak_reserved_bytes=e.peak_reserved,
         optional_128="deferred to prioritize paired primary coverage and stress"))
    print(f"Pilot {pilot_s:.1f}s, core projection {projected_core:.0f}s plus references", flush=True)
    if projected_core > cfg["max_seconds"] * .85:
        raise TimeoutError("Pilot projection leaves insufficient budget for the primary paired plan")
    for name in cfg["checkpoints"]:
        for index, seed in enumerate(cfg["development_seeds"]):
            rows = e.manifest(seed, count)
            for size in sizes:
                chosen = [a for a in arms if a["id"] not in PILOT_ARMS] if seed == cfg["pilot_seed"] and size == 8 else arms
                print("development", name, seed, size, flush=True)
                e.run_batch("development", name, seed, rows[:size], chosen, str(seed), turn=index + size)
    selected, reasons, scores = choose(e.development, arms, cfg)
    dump(e.directory / "selection.json", dict(arms=selected, reasons=reasons, development_scores=scores))
    print("Frozen held-out selection", [a["id"] for a in selected], flush=True)
    for name in cfg["checkpoints"]:
        for index, seed in enumerate(cfg["heldout_seeds"]):
            rows = e.manifest(seed, count)
            for size in sizes:
                print("heldout", name, seed, size, flush=True)
                e.run_batch("heldout", name, seed, rows[:size], selected, str(seed), turn=index + size)
    return selected


def stress(e, selected):
    for name in e.cfg["checkpoints"]:
        print("endpoint", name, flush=True)
        rows = e.manifest(STRESS_SEED, 1, endpoint=True)
        for group, key in ((rows[:-1], "near"), (rows[-1:], "one")):
            e.run_batch("endpoint", name, STRESS_SEED, group, selected, "endpoint", turn=len(group))
    event = load_capture(CAPTURE)
    previous = json.loads((HISTORICAL / "config.json").read_text(encoding="utf8"))
    if file_digest_from_path(CAPTURE) != previous["sha256"]:
        raise ValueError("Historical capture identity mismatch")
    b = event["batch"]
    inputs = [dict(sample_id=i, cohort="historical", t=float(b["t"][i]), x0=b["X0"][i].tolist(),
                   x1=b["X1"][i].tolist(), xt=b["Xt"][i].tolist()) for i in range(len(b["t"]))]
    if inputs != json.loads((HISTORICAL / "inputs.json").read_text(encoding="utf8")):
        raise ValueError("Historical represented inputs mismatch")
    e.record("inputs.jsonl", dict(cohort="historical", sha256=previous["sha256"], rows=inputs))
    e.models_for("historical-plain", reconstruct_gaussian_checkpoint(event["state"], device=e.device))
    cases = [dict(id="retry", family="original", historical_retry=True),
             dict(id="v1", family="v1", kind="fixed", threshold=.001)]
    for allocation, restart in (("selective", "current"), ("selective", "xt"), ("whole", "current")):
        cases.append(dict(id=f"{allocation}-{restart}", family=f"{allocation}-fixed", first="production",
                          allocation=allocation, kind="fixed", threshold=e.cfg["historical_threshold"],
                          restart=restart, historical=True))
    print("historical original layout", flush=True)
    scored = [inputs[i] for i in previous["selected"][:8]]
    e.run_batch("historical", "historical-plain", 42, inputs, cases, "historical", scored=scored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if set(cfg["development_seeds"]) & set(cfg["heldout_seeds"]):
        parser.error("Development and held-out seeds must be disjoint")
    if not torch.cuda.is_available():
        parser.error("Primary Gaussian experiments require CUDA")
    torch.set_num_threads(1)
    started = perf_counter()
    path = create_run_directory(Path("adaptive_experiments/runs"), "gaussian-evaluation")
    print(path, flush=True)
    root = Path.cwd().as_posix()
    commit = subprocess.check_output(["git", "-c", f"safe.directory={root}", "rev-parse", "HEAD"], text=True).strip()
    sources = [Path(f"adaptive_experiments/{n}.py") for n in (
        "gaussian_evaluation", "selective", "accuracy_policy", "run_frozen", "run_baseline",
        "production", "reference", "fidelity", "checkpoints", "spike_replay")] + [Path("ofmsrc/inverse.py")]
    dump(path / "config.json", cfg | dict(revision=commit, device=torch.cuda.get_device_name(),
         platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
         cuda=torch.version.cuda, source_sha256={p.as_posix(): file_digest_from_path(p) for p in sources}))
    evaluation = Evaluation(path, cfg, started + min(5400, cfg["max_seconds"]))
    status = {"status": "complete"}
    try:
        selected = ordinary(evaluation, arm_grid(cfg))
        stress(evaluation, selected)
    except BaseException as exc:
        status.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        dump(path / "status.json", status | dict(elapsed_seconds=perf_counter()-started,
             peak_reserved_bytes=evaluation.peak_reserved))


if __name__ == "__main__":
    main()
