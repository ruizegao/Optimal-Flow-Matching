"""Optional 128-row scaling diagnostic after the locked core evaluation."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from .gaussian_evaluation import Evaluation, arm_grid, dump
from .output import create_run_directory
from .spike_replay import file_digest_from_path

SEED = 9403
ARMS = ("original", "tight-0.001", "selective-fixed-0.001", "whole-fixed-0.001")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("core", type=Path)
    args = parser.parse_args()
    cfg = json.loads((args.core / "config.json").read_text())
    status = json.loads((args.core / "status.json").read_text())
    if status["status"] != "complete":
        parser.error("Finish the paired core evaluation first")
    remaining = min(cfg["max_seconds"], 5400) - status["elapsed_seconds"]
    size = cfg["optional_larger_batch"]
    if SEED in set(cfg["heldout_seeds"]) | set(cfg["development_seeds"]):
        parser.error("Larger-batch scaling seed must be independent")
    pilot = json.loads((args.core / "pilot.json").read_text())
    estimated = 1.5 * (pilot["per_arm_row_seconds"] * len(ARMS) + 1.5) * size * len(cfg["checkpoints"])
    if estimated >= remaining:
        print(f"Optional scaling skipped. Estimated {estimated:.0f}s with {remaining:.0f}s remaining.")
        return
    torch.set_num_threads(1)
    started = perf_counter()
    directory = create_run_directory(args.core.parent, "gaussian-scaling")
    print(directory, flush=True)
    dump(directory / "config.json", cfg | dict(core=str(args.core), scaling_seed=SEED, scaling_arms=ARMS,
         scaling_budget=remaining, scaling_projection=estimated,
         scaling_source_hashes={Path(__file__).name: file_digest_from_path(Path(__file__)),
             "gaussian_evaluation.py": file_digest_from_path(Path(__file__).with_name("gaussian_evaluation.py"))}))
    experiment = Evaluation(directory, cfg, started + remaining)
    outcome = {"status": "complete"}
    try:
        rows = experiment.manifest(SEED, size)
        for name in cfg["checkpoints"]:
            print("scaling", name, size, flush=True)
            experiment.run_batch("scaling", name, SEED, rows, [a for a in arm_grid(cfg) if a["id"] in ARMS], str(SEED))
    except BaseException as exc:
        outcome.update(status="interrupted", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        dump(directory / "status.json", outcome | dict(elapsed_seconds=perf_counter()-started,
             peak_reserved_bytes=experiment.peak_reserved))


if __name__ == "__main__":
    main()
