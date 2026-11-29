"""Portable paired Gaussian OFM continuation from a shared published checkpoint."""
import argparse
from collections import deque
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
from types import SimpleNamespace
from time import perf_counter

import torch

from ofmsrc.ihv import BruteforceIHVParams, ofm_ihv_bruteforce
from ofmsrc.inverse import TorchlbfgsInvParams, ofm_inverse, ofm_inverse_grad_norms
from ofmsrc.tools import EMA, freeze_context
from .accuracy_policy import AccuracyPolicy
from .checkpoints import load_gaussian_checkpoint, GaussianCheckpoint
from .fidelity import EPS
from .output import create_run_directory
from .production import synchronize
from .selective import RefinementBudget, selective_solve
from .spike_replay import file_digest_from_path

CONFIG = Path(__file__).with_suffix(".json")
PRIOR = Path("adaptive_experiments/runs/gaussian-evaluation-b36885963a684f5595eb22475cebb651")
CENTERS = torch.tensor([[1,0],[-1,0],[0,1],[0,-1],
                        [2**-.5,2**-.5],[2**-.5,-2**-.5],[-2**-.5,2**-.5],[-2**-.5,-2**-.5]])


class Batches:
    """Replicate the teammate's full-range independent Eight Gaussians draws."""
    def __init__(self, seed):
        self.generator = torch.Generator().manual_seed(seed)
        self.python = random.Random(seed)

    def sample(self, n, device):
        x0 = torch.randn(n, 2, generator=self.generator)
        x1 = .4 * torch.randn(n, 2, generator=self.generator)
        x1 += 3 * CENTERS[self.python.choices(range(8), k=n)]
        t = torch.rand(n, generator=self.generator) + 1e-8
        x0, x1, t = (x.to(device) for x in (x0, x1, t))
        return x0, x1, x0 * (1 - t[:, None]) + x1 * t[:, None], t


def sliced_w2(prediction, target):
    angles = torch.arange(128, device=target.device, dtype=target.dtype) * (math.pi / 128)
    directions = torch.stack((angles.cos(), angles.sin()))
    delta = (prediction @ directions).sort(dim=0).values - (target @ directions).sort(dim=0).values
    return delta.square().mean().sqrt().item()


def append(path, payload):
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(payload) + "\n")


def dump(path, payload):
    with path.open("x", encoding="utf8") as stream:
        json.dump(payload, stream, indent=2)


def fingerprint(tensors):
    digest = sha256()
    for value in tensors:
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def magnitude(tensors):
    terms = [p.detach().square().sum() for p in tensors]
    return torch.stack(terms).sum().sqrt().item()


class Continuation:
    def __init__(self, checkpoint, arm, seed, cfg, device):
        self.name, self.seed, self.cfg, self.device = arm, seed, cfg, device
        self.data = Batches(seed)
        self.model = deepcopy(checkpoint.model).train().requires_grad_(True)
        self.amort = deepcopy(checkpoint.amortizer).train().requires_grad_(True)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg["outer_adam_lr"])
        self.amort_opt = torch.optim.Adam(self.amort.parameters(), lr=cfg["amortizer_adam_lr"])
        self.ema = EMA(0, betas=cfg["ema_betas"])
        self.elapsed = 0.
        self.iteration = 0
        self.recent = deque(maxlen=cfg["spike_baseline_window"])
        self.failed = False
        self.heldout = Batches(cfg["evaluation_seed"]).sample(cfg["evaluation_rows"], device)

    def inverse(self, xt, t, initial):
        config = self.cfg["arms"][self.name]
        if self.name == "selective":
            checkpoint = SimpleNamespace(model=self.model, initial_guess=lambda x, s: initial)
            budget = RefinementBudget(**{k: config[k] for k in (
                "rounds", "wrapper_calls", "closure_evaluations", "gradient_samples_per_row")})
            result = selective_solve(checkpoint, xt, t, AccuracyPolicy(config["kind"], config["threshold"]),
                                     budget, initial_tolerance=config["initial_tolerance"],
                                     initial_cap=config["initial_cap"], restart=config["restart"],
                                     displacement_limit=config["displacement_limit"])
            eligible = t >= self.cfg["t_min"]
            # The inherited amortizer rule uses native final L2 residuals across all arms.
            norms = ofm_inverse_grad_norms(self.model, result.z[eligible], xt[eligible], t[eligible])
            work = result.work
            return result.z, norms, dict(closure_evaluations=work["closure_evaluations"],
                gradient_samples=work["gradient_samples"] + int(eligible.sum()),
                optimizer_iterations=work["optimizer_iterations"], unresolved=work["unresolved"],
                assessment_seconds=work["assessment_and_management_seconds"],
                refinement_overshoot=work["overshoot"], retry_count=None,
                refinement_selected_rows=sum(len(r["selected"]) for r in work["rounds"]))
        params = TorchlbfgsInvParams(lbfgs_params=dict(tolerance_grad=config["tolerance"], line_search_fn=None),
            max_iter=config["wrapper_cap"], initial_guess=initial, report_final_norms=True,
            wolfe_retry_displacement=config["retry_displacement"], t_min=self.cfg["t_min"])
        stats = {}
        z = ofm_inverse(self.model, xt, t, params, stats)
        retries = int(bool(stats.get("wolfe_retried", False)))
        n = stats["n_eligible"]
        return z, stats["norms"], dict(closure_evaluations=stats["func_evals"],
            gradient_samples=n*(stats["func_evals"] + ((1+retries) if n else 0)),
            optimizer_iterations=stats["inner_iterations"], retry_count=retries,
            unresolved=None, assessment_seconds=0.0)

    def evaluate(self, check=False):
        x0, x1, _, _ = self.heldout
        state = list(self.model.state_dict().values()) + list(self.amort.state_dict().values())
        original = fingerprint(state) if check else None
        with freeze_context(self.model):
            quality = sliced_w2(self.model.push_nograd(x0), x1)
            if check:
                hessian = self.model.hessian_nograd(x0[:2]).squeeze(1)
                minimum = torch.linalg.eigvalsh((hessian+hessian.mT)/2).min().item()
                if not math.isfinite(minimum) or minimum < -1e-5:
                    raise FloatingPointError(f"Sampled Hessian check failed: {minimum}")
        if check and original != fingerprint(state):
            raise RuntimeError("Evaluation mutated model or amortizer values")
        if not math.isfinite(quality):
            raise FloatingPointError("Nonfinite held-out transport")
        return quality

    def step(self, probe=False):
        synchronize(self.device)
        start = perf_counter()
        x0, x1, xt, t = self.data.sample(self.cfg["batch_size"], self.device)
        z_init = xt + t[:, None] * self.amort(torch.cat((xt, t[:, None]), dim=1))
        synchronize(self.device)
        solve_start = perf_counter()
        z, norms, work = self.inverse(xt, t, z_init.detach())
        synchronize(self.device)
        inverse_seconds = perf_counter() - solve_start
        vector = 2*(x0-z)/(t[:, None]+EPS)
        true_loss = vector.square().sum(1).mean().item()
        if not math.isfinite(true_loss) or not norms.isfinite().all():
            raise FloatingPointError("Nonfinite inverse or true OFM loss")
        chunk = self.cfg["hessian_chunk"]
        with freeze_context(self.model):
            lhs = torch.cat([ofm_ihv_bruteforce(self.model, zz.detach().clone(), vv, tt, BruteforceIHVParams())
                             for zz, vv, tt in zip(z.split(chunk),vector.split(chunk),t.split(chunk))])
        proxy = (lhs * self.model.push(z.detach())).sum(1).mean()
        proxy_value = proxy.item()
        if not math.isfinite(proxy_value):
            raise FloatingPointError("Nonfinite implicit proxy")
        self.opt.zero_grad(set_to_none=True)
        proxy.backward()
        gradient = magnitude(p.grad for p in self.model.parameters() if p.grad is not None)
        if not math.isfinite(gradient):
            raise FloatingPointError("Nonfinite outer gradient")
        track = probe or (self.iteration+1) % self.cfg["eval_every"] == 0
        # Exclude optional snapshot and update diagnostics from measured training time.
        synchronize(self.device)
        pause = perf_counter()
        before = [p.detach().clone() for p in self.model.parameters()] if track else []
        amort_before = [p.detach().clone() for p in self.amort.parameters()] if probe else []
        synchronize(self.device)
        offline = perf_counter() - pause
        self.opt.step()
        self.model.convexify()
        self.ema(self.model)
        valid = norms <= self.cfg["amortizer_target_residual_gate"]
        solved = t >= self.cfg["t_min"]
        valid_count = int(valid.sum())
        amort_loss = None
        if valid_count:
            loss = (z_init[solved][valid] - z[solved][valid]).square().sum(1).mean()
            self.amort_opt.zero_grad(set_to_none=True)
            loss.backward()
            self.amort_opt.step()
            amort_loss = loss.item()
            if not math.isfinite(amort_loss):
                raise FloatingPointError("Nonfinite amortizer loss")
        synchronize(self.device)
        iteration_seconds = perf_counter() - start - offline
        self.iteration += 1
        self.elapsed += iteration_seconds
        update = magnitude(p-old for p, old in zip(self.model.parameters(),before)) if before else None
        amort_update = magnitude(p-old for p, old in zip(self.amort.parameters(),amort_before)) if amort_before else None
        if update is not None and not math.isfinite(update):
            raise FloatingPointError("Nonfinite parameter update")
        if probe and (update == 0 or (valid_count and (amort_update == 0 or not math.isfinite(amort_update)))):
            raise RuntimeError("Pilot expected nonzero finite parameter updates")
        recent = statistics.median(self.recent) if len(self.recent) >= 20 else None
        spike_ratio = true_loss / recent if recent and recent > 0 else None
        self.recent.append(true_loss)
        return dict(step=self.iteration, true_loss=true_loss, proxy=proxy_value, gradient_norm=gradient,
                    update_norm=update, amortizer_update_norm=amort_update, amortizer_loss=amort_loss,
                    amortizer_targets=valid_count, residual_above_common_gate=int((~valid).sum()),
                    residual_max=norms.max().item() if len(norms) else None, eligible=int(solved.sum()),
                    spike_ratio=spike_ratio, spike=spike_ratio is not None and spike_ratio >= self.cfg["spike_factor"],
                    iteration_seconds=iteration_seconds, elapsed_seconds=self.elapsed,
                    inverse_seconds=inverse_seconds, input_fingerprint=fingerprint((x0,x1,xt,t)) if probe else None,
                    **work)


def run(output, cfg, checkpoint, device, deadline):
    timings = torch.cuda.max_memory_reserved
    labels = ("original","tight","selective")
    by_seed = {}
    for seed in cfg["practical_seeds"]:
        by_seed[seed] = {arm: Continuation(checkpoint, arm, seed, cfg, device) for arm in labels}

    def execute(trainer, horizon, pilot=False):
        identity = dict(seed=trainer.seed, arm=trainer.name)
        if trainer.iteration == 0:
            append(output / "quality.jsonl", identity | dict(step=0, elapsed_seconds=0.,
                                      sliced_w2=trainer.evaluate(check=True)))
        while trainer.iteration < horizon and not trainer.failed:
            if perf_counter() >= deadline:
                raise TimeoutError("Cumulative practical validation budget reached")
            try:
                record = trainer.step(probe=pilot)
            except (FloatingPointError, torch.linalg.LinAlgError) as exc:
                trainer.failed = True
                append(output / "failures.jsonl", identity | dict(step=trainer.iteration+1,error=str(exc)))
                if pilot:
                    raise
                break
            append(output / "training.jsonl", identity | record)
            if trainer.iteration % cfg["eval_every"] == 0 or trainer.iteration == horizon:
                append(output / "quality.jsonl", identity | dict(step=trainer.iteration,
                       elapsed_seconds=trainer.elapsed,sliced_w2=trainer.evaluate(check=pilot)))
            if trainer.iteration % 100 == 0:
                print(trainer.seed, trainer.name, trainer.iteration, flush=True)

    first = cfg["practical_seeds"][0]
    start = perf_counter()
    for arm in labels:
        print("pilot", first, arm, flush=True)
        execute(by_seed[first][arm], cfg["pilot_steps"], pilot=True)
    pilot_elapsed = perf_counter()-start
    rows = [json.loads(line) for line in (output/"training.jsonl").read_text().splitlines()]
    for step in range(1,cfg["pilot_steps"]+1):
        if len({r["input_fingerprint"] for r in rows if r["step"]==step}) != 1:
            raise RuntimeError("Paired pilot inputs differ")
    projected_step = 1.6 * pilot_elapsed / (len(labels)*cfg["pilot_steps"])
    horizon = next((n for n in cfg["horizons"]
                    if projected_step*n*len(labels)*len(by_seed) <= deadline-perf_counter()), None)
    dump(output/"pilot.json",dict(seconds=pilot_elapsed,horizon=horizon,seconds_per_step_with_margin=projected_step,
                                peak_reserved_bytes=timings(),paired_input_hashes_verified=True))
    if horizon is None:
        raise TimeoutError("Pilot projects no feasible common horizon")
    for i, (seed, trainers) in enumerate(by_seed.items()):
        for arm in labels[i:]+labels[:i]:
            print("continuation", seed, arm, horizon, flush=True)
            execute(trainers[arm],horizon)
    return horizon


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    selected = json.loads((PRIOR / "selection.json").read_text())
    chosen = next(r["id"] for r in selected["reasons"]
                  if r["family"]=="selective-time_scaled" and r["target"]==.001)
    if cfg["arms"]["selective"]["id"] != chosen:
        raise ValueError("Practical AS-LBFGS arm differs from the frozen development choice")
    if not torch.cuda.is_available():
        raise RuntimeError("Practical training requires CUDA")
    torch.set_num_threads(1)
    device = torch.device("cuda")
    started = perf_counter()
    path = Path(cfg["checkpoint"])
    if file_digest_from_path(path) != cfg["sha256"]:
        raise ValueError("Gaussian checkpoint identity mismatch")
    checkpoint = load_gaussian_checkpoint(path,device=device)
    if checkpoint.next_iteration != 30000 or checkpoint.amortizer is None:
        raise ValueError("Expected the completed matching-amortizer checkpoint")
    output = create_run_directory(Path("adaptive_experiments/runs"),"practical-training")
    print(output, flush=True)
    root = Path.cwd().as_posix()
    commit = subprocess.check_output(["git","-c",f"safe.directory={root}","rev-parse","HEAD"],text=True).strip()
    paths = [Path("adaptive_experiments")/name for name in
             ("practical_training.py","selective.py","accuracy_policy.py","checkpoints.py")]
    paths += [Path("ofmsrc/inverse.py"),Path("ofmsrc/ihv.py"),Path("ofmsrc/tools.py")]
    dump(output/"config.json",cfg | dict(commit=commit,python=platform.python_version(),platform=platform.platform(),
         torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),dtype="float32",
         selection_sha256=file_digest_from_path(PRIOR/"selection.json"),
         source_sha256={p.as_posix():file_digest_from_path(p) for p in paths},
         initial_state_sha256=fingerprint(list(checkpoint.model.state_dict().values())+
                                           list(checkpoint.amortizer.state_dict().values()))))
    status = {"status":"complete"}
    try:
        status["planned_horizon"] = run(output,cfg,checkpoint,device,started+min(cfg["budget_seconds"],5400))
    except BaseException as exc:
        status.update(status="interrupted",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        dump(output/"status.json",status | dict(wall_seconds=perf_counter()-started,
             peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    main()
