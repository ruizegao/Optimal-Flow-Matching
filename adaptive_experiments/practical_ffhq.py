"""Two paired FFHQ held-out latent batches with independent CPU references."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from .accuracy_policy import AccuracyPolicy
from .fidelity import parameter_gradient, point_diagnostics
from .ffhq_feasibility import DEFAULT, HASH, load_latent_checkpoint
from .output import create_run_directory
from .practical_training import CONFIG, append, dump, fingerprint
from .production import solve_production
from .reference import solve_reference
from .run_frozen import evaluate_batch
from .selective import RefinementBudget, initial_solve, selective_solve, timed
from .spike_replay import file_digest_from_path

ASSETS = {
    "latents.npy": (143360128, "46237baaccace670b953de74d62a689b9bdacad50207f97b166c4746f79fb684"),
    "age.npy": (560128, "0662e232785ca5674bd8c1cf9699bb570ec7b6265191ee62c2d05688994bfe25"),
}
SEEDS = (9701,9702)
BATCH_ROWS = 2


def inputs(cache):
    data = {}
    for name,(size,digest) in ASSETS.items():
        path = cache/name
        if path.stat().st_size != size or file_digest_from_path(path) != digest:
            raise ValueError(f"FFHQ data identity mismatch: {name}")
        data[name] = np.load(path,mmap_mode="r",allow_pickle=False)
    latents,ages = data["latents.npy"],data["age.npy"].reshape(-1)
    if latents.shape != (70000,512) or latents.dtype != np.float32 or ages.shape != (70000,):
        raise ValueError("Invalid latent or age array schema")
    heldout = ages[60000:]
    populations = (np.flatnonzero(heldout >= 18)+60000,
                   np.flatnonzero((heldout < 18)&(heldout != -1))+60000)
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        ids = [pool[torch.randint(len(pool),(BATCH_ROWS,),generator=rng).numpy()] for pool in populations]
        x0,x1 = [torch.from_numpy(latents[idx]).cuda() for idx in ids]
        t = torch.rand(BATCH_ROWS,generator=rng).cuda()+1e-8
        xt = (1-t[:,None])*x0 + t[:,None]*x1
        rows = [dict(sample_id=i,cohort="ffhq_heldout",source_index=int(ids[0][i]),
                     target_index=int(ids[1][i]),t=float(t[i]),x0=x0[i].tolist(),x1=x1[i].tolist(),
                     xt=xt[i].tolist()) for i in range(BATCH_ROWS)]
        yield seed,rows,xt,t


def run(out,cache,cfg,deadline):
    cpu,amort,payload = load_latent_checkpoint(DEFAULT)
    gradient_model = deepcopy(cpu).requires_grad_(True)
    model = deepcopy(cpu).cuda().float()
    amortizer = amort.cuda().float()
    def initial(xt,t):
        return xt+t[:,None]*amortizer(torch.cat((xt,t[:,None]),dim=1))
    checkpoint = SimpleNamespace(model=model,amortizer=amortizer,initial_guess=initial)
    values = list(model.state_dict().values())+list(amortizer.state_dict().values())
    before = fingerprint(values)
    opts = cfg["arms"]["selective"]
    budget = RefinementBudget(**{k:opts[k] for k in
               ("rounds","wrapper_calls","closure_evaluations","gradient_samples_per_row")})
    mu = cpu.strong_convexity
    torch.cuda.reset_peak_memory_stats()
    for seed,group,xt,t in inputs(cache):
        print("FFHQ",seed,flush=True)
        append(out/"inputs.jsonl",dict(seed=seed,rows=group))
        refs = {}
        for row in group:
            if perf_counter() >= deadline:
                raise TimeoutError("FFHQ reference time budget reached")
            s = row["t"]
            x = torch.tensor(row["xt"],dtype=torch.float64)
            x0 = torch.tensor(row["x0"],dtype=torch.float64)
            result = solve_reference(cpu,x,s,potential_strong_convexity=mu)
            ihv = grad = None
            ref_diag_started = perf_counter()
            if result.accepted:
                _,ihv = point_diagnostics(cpu,x0,x,s,result.z)
                if ihv is not None:
                    grad = parameter_gradient(gradient_model,result.z,ihv)
            info = {k:v for k,v in vars(result).items() if k not in {"trace","z"}}
            info.update(seed=seed,sample_id=row["sample_id"],t=s,accepted=result.accepted,
                        z=result.z.tolist(),global_curvature=(1-s)+s*mu,
                        gradient_available=grad is not None and bool(grad.isfinite().all()),
                        reference_diagnostic_seconds=perf_counter()-ref_diag_started)
            append(out/"references.jsonl",info)
            refs[row["sample_id"]] = result,ihv,grad,info
        arms = [
            ("original",lambda:solve_production(checkpoint,"mlp-retry",xt,t)),
            ("tight",lambda:initial_solve(checkpoint,xt,t,tolerance=cfg["arms"]["tight"]["tolerance"],
                                           cap=cfg["arms"]["tight"]["wrapper_cap"])),
            ("selective",lambda:selective_solve(checkpoint,xt,t,AccuracyPolicy(opts["kind"],opts["threshold"]),
                    budget,initial_tolerance=opts["initial_tolerance"],initial_cap=opts["initial_cap"],
                    displacement_limit=opts["displacement_limit"],restart=opts["restart"])),
        ]
        offset = SEEDS.index(seed)
        for name,arm in arms[offset:]+arms[:offset]:
            if perf_counter() >= deadline:
                raise TimeoutError("FFHQ diagnostic time budget reached")
            sol,elapsed = timed(xt.device,arm)
            if name=="original" and sol.work.get("closure_evaluations") is not None:
                eligible=int((t>=cfg["t_min"]).sum())
                calls=sol.work["closure_evaluations"]+((1+sol.work["retry_count"]) if eligible else 0)
                sol.work.update(gradient_calls=calls,gradient_samples=calls*eligible)
            tic=perf_counter()
            rows,aggregate=evaluate_batch(cpu,gradient_model,name,group,sol,refs)
            for row in rows:
                row["global_curvature_lower_bound"]=(1-row["t"])+row["t"]*mu
                if row.get("residual_l2") is not None:
                    row["solution_error_bound"]=row["residual_l2"]/row["global_curvature_lower_bound"]
            append(out/"measurements.jsonl",dict(seed=seed,arm=name,rows=rows,
                   work=sol.work|aggregate|dict(end_to_end_seconds=elapsed,
                         diagnostic_seconds=perf_counter()-tic,
                         nonfinite_or_missing_rows=BATCH_ROWS if sol.z is None else
                         int((~sol.z.isfinite().all(dim=1)).sum()))))
    if before != fingerprint(values):
        raise RuntimeError("Frozen deployed checkpoint was mutated")
    return payload["next_iteration"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path(".cache/ofm-ffhq"))
    parser.add_argument("--training-run",type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    training=json.loads((args.training_run/"status.json").read_text())
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("FFHQ deployed solves require CUDA")
    started=perf_counter()
    out=create_run_directory(Path("adaptive_experiments/runs"),"practical-ffhq")
    print(out,flush=True)
    budget=min(900, cfg["budget_seconds"]-training["wall_seconds"]-60)
    paths=[Path(__file__),Path("adaptive_experiments/reference.py"),Path("adaptive_experiments/selective.py")]
    dump(out/"config.json",dict(checkpoint=str(DEFAULT),checkpoint_sha256=HASH,assets=ASSETS,seeds=SEEDS,
         batch_size=BATCH_ROWS,training=str(args.training_run),arms=cfg["arms"],cache=str(args.cache),
         budget_seconds=budget,dtype="CUDA float32 / CPU float64",torch=torch.__version__,cuda=torch.version.cuda,
         device=torch.cuda.get_device_name(),policy_curvature="conservative Gaussian form 1-t, unchanged",
         reference_potential_m=1e-6,source_sha256={str(p):file_digest_from_path(p) for p in paths}))
    status={"status":"complete"}
    try:
        status["checkpoint_step"]=run(out,args.cache,cfg,started+budget)
    except BaseException as exc:
        status.update(status="interrupted",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        dump(out/"status.json",status|dict(wall_seconds=perf_counter()-started,
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
