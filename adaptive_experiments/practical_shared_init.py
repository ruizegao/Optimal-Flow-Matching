"""Secondary shared-initialization Gaussian pilot with the locked solver arms."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from ofmsrc.icnn import ICNN2CPF
from ofmsrc.model_tools import id_pretrain_model
from .checkpoints import GaussianCheckpoint
from .output import create_run_directory
from .practical_training import CONFIG, dump, fingerprint, run
from .spike_replay import file_digest_from_path

INIT_SEED=9610
TRAIN_SEEDS=[9611,9612]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary",type=Path)
    parser.add_argument("ffhq",type=Path)
    args=parser.parse_args()
    cfg=json.loads(CONFIG.read_text(encoding="utf-8-sig"))
    used=sum(json.loads((path/"status.json").read_text())["wall_seconds"] for path in (args.primary,args.ffhq))
    remaining=min(5400,cfg["budget_seconds"])-used-60
    if remaining<1400:
        raise TimeoutError(f"Secondary training skipped with {remaining:.0f} seconds remaining")
    cfg["practical_seeds"]=TRAIN_SEEDS
    cfg["horizons"]=[100,75]
    started=perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(INIT_SEED)
    device=torch.device("cuda")
    out=create_run_directory(Path("adaptive_experiments/runs"),"practical-shared-init")
    print(out,flush=True)
    dump(out/"config.json",cfg|dict(initialization_seed=INIT_SEED,pretrain_steps=200,
        pretrain_lr=.01,pretrain_std=4.,torch=torch.__version__,cuda=torch.version.cuda,
        cumulative_time_before_start=used,primary=str(args.primary),ffhq=str(args.ffhq),
        source_sha256={p:file_digest_from_path(Path(p)) for p in (
            "adaptive_experiments/practical_training.py","adaptive_experiments/practical_shared_init.py",
            "ofmsrc/model_tools.py")}))
    status={"status":"complete"}
    try:
        model=ICNN2CPF(dim=2,dimh=1024,num_hidden_layers=2,batch_size=cfg["batch_size"],
                       actnorm_initialized=False).to(device)
        sampler=torch.distributions.Normal(torch.zeros(2,device=device),torch.full((2,),4.,device=device))
        id_pretrain_model(model,sampler,n_max_iterations=200,batch_size=cfg["batch_size"],lr=.01,verbose=False)
        model.zero_grad(set_to_none=True)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(INIT_SEED+1)
            amort=nn.Sequential(nn.Linear(3,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))
            nn.init.zeros_(amort[-1].weight)
            nn.init.zeros_(amort[-1].bias)
        amort=amort.to(device)
        ckpt=GaussianCheckpoint(model,amort,cfg,0)
        dump(out/"initialized.json",dict(pretrain_seconds=perf_counter()-started,
            initial_state_sha256=fingerprint(list(model.state_dict().values())+list(amort.state_dict().values()))))
        status["planned_horizon"]=run(out,cfg,ckpt,device,started+remaining)
    except BaseException as exc:
        status.update(status="interrupted",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        dump(out/"status.json",status|dict(wall_seconds=perf_counter()-started,
             peak_reserved_bytes=torch.cuda.max_memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    main()
