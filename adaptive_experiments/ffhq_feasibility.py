"""Protected FFHQ checkpoint and single-row numerical feasibility checks."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from ofmsrc.icnn import DenseICNN
from .checkpoints import _load_state
from .fidelity import point_diagnostics, parameter_gradient
from .output import create_run_directory
from .practical_training import fingerprint
from .reference import solve_reference
from .spike_replay import file_digest_from_path

DEFAULT = Path("cc_experiments/ffhq_results/mlp-retry/seed_42/model.pt")
HASH = "088b42259c48bfb8a15b6339cb494be36b0dfa01e576ca70c885b28dbcaaceb8"


def load_latent_checkpoint(path):
    if file_digest_from_path(path) != HASH:
        raise ValueError("Unexpected FFHQ model export hash")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    settings = payload["config"]
    if settings["method"] != "mlp-retry" or payload["next_iteration"] != 30000 or not settings["ffhq_data"]:
        raise ValueError("Expected the completed matching-amortizer FFHQ export")
    dim = payload["model"]["quadratic_layers.0.weight"].shape[1]
    if dim != 512 or payload["amortizer"]["0.weight"].shape[1] != dim + 1:
        raise ValueError("Unexpected FFHQ coordinate or amortizer dimension")
    m = 1e-6  # inherited DenseICNN constructor default used by cc_experiments.train.new_model
    with torch.random.fork_rng(devices=[]):
        model = DenseICNN(dim, [settings["width"]]*2, batch_size=settings["batch_size"],
                         strong_convexity=m).double()
        amortizer = nn.Sequential(nn.Linear(dim+1,64),nn.SiLU(),nn.Linear(64,64),
                                  nn.SiLU(),nn.Linear(64,dim)).double()
    _load_state(model,payload["model"],"model")
    _load_state(amortizer,payload["amortizer"],"amortizer")
    for layer in (*model.convex_layers, model.final_layer):
        if not (layer.weight >= 0).all():
            raise ValueError("Checkpoint violates inherited positive-weight constraints")
    return model.eval().requires_grad_(False), amortizer.eval().requires_grad_(False), payload


def check(path, output):
    started = perf_counter()
    model, amortizer, payload = load_latent_checkpoint(path)
    state = list(model.state_dict().values())+list(amortizer.state_dict().values())
    digest = fingerprint(state)
    dim = model.dim
    m = model.strong_convexity
    target = torch.linspace(-.1,.1,dim,dtype=torch.float64)
    push = model.push_nograd(target[None]).squeeze(0)
    value = model(target[None]).item()
    gradient_model = deepcopy(model).requires_grad_(True)
    checks = []
    for t in (.5,.99):
        # Construct an inverse with known minimizer for numerical feasibility only.
        xt = (1-t)*target+t*push
        time_column = torch.full((1,1),t,dtype=xt.dtype)
        initial = xt + t*amortizer(torch.cat((xt[None],time_column),dim=1)).squeeze(0)
        if not initial.isfinite().all():
            raise FloatingPointError("Nonfinite latent warm start")
        solution = solve_reference(model,xt,t,potential_strong_convexity=m)
        info = {k:v for k,v in vars(solution).items() if k not in {"trace","z"}}
        info.update(t=t,global_curvature=(1-t)+t*m,accepted=solution.accepted,
                    constructed_coordinate_error=(solution.z-target).norm().item())
        if solution.accepted:
            tic = perf_counter()
            _, ihv = point_diagnostics(model,torch.zeros_like(xt),xt,t,solution.z)
            g = None if ihv is None else parameter_gradient(gradient_model,solution.z,ihv)
            info.update(ihv_finite=ihv is not None and bool(ihv.isfinite().all()),
                        parameter_gradient_finite=g is not None and bool(g.isfinite().all()),
                        parameter_gradient_elements=None if g is None else g.numel(),
                        gradient_diagnostic_seconds=perf_counter()-tic)
        checks.append(info)
    if digest != fingerprint(state):
        raise RuntimeError("Frozen FFHQ state changed during feasibility checks")
    return dict(checkpoint=str(path),sha256=HASH,architecture="DenseICNN",dim=dim,model_output=1,
                potential_strong_convexity=m,amortizer_dimensions=[513,64,64,512],
                config=payload["config"],iteration=payload["next_iteration"],dtype="cpu float64",
                torch=torch.__version__,feasibility_only=True,genuine_paired_results=False,
                potential=value, input_gradient_finite=bool(push.isfinite().all()),
                frozen_state_verified=True,checks=checks,wall_seconds=perf_counter()-started)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    directory = create_run_directory(Path("adaptive_experiments/runs"),"ffhq-feasibility")
    print(directory, flush=True)
    outcome = check(args.checkpoint,directory)
    (directory/"feasibility.json").write_text(json.dumps(outcome, indent=2), encoding="utf8")
    print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    main()
