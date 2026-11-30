"""Run a grid of train.py jobs (variants x seeds) over the given GPUs, a fixed number at a time.

A variant is a method plus optional tricks joined by '+':
  m<M>        strong convexity: add M/2 |x|^2 to the potential      (--strong-convexity M)
  clipx<K>    clip the gradient to K x its recent median norm         (--clip-grad-factor K)
  clip<C>     clip the gradient to norm C                             (--clip-grad-norm C)
  tol<T>      inverse tolerance other than the method default        (--tolerance T)
  cgf<F>      newton only: CG forcing term per Newton step, default 0.5 (--cg-forcing F)
  ihvcg       other methods: H^-1 v by CG instead of full Hessians      (--ihv-cg)
e.g. `plain`, `newton`, `newton+m0.01`, `plain+clipx10`, `newton+tol0.001+cgf0.1`, `wolfe+ihvcg`. Each run lands in
<output>/<variant>/seed_<seed>/ (train.py's naming), with its log in <output>/logs/.
Finished runs are skipped quickly (train.py resumes and finds nothing to do), so rerunning the
same command after an interruption continues where it stopped.

For wall-clock comparisons use --jobs-per-gpu 1 on otherwise idle GPUs: jobs that share a GPU
slow each other down unevenly.

On a SLURM cluster use cc_experiments/run_ffhq.sh, which calls `--train-args` and `--run-name`
to turn a variant into train.py arguments and its run directory name. `--status` shows progress.

Examples (repository root):
  python cc_experiments/run_grid.py --list
  python cc_experiments/run_grid.py --status --output $SCRATCH/ofm_grid_toy
  python cc_experiments/run_grid.py --gpus 0 1 2 3 --seeds 42 43 44
  python cc_experiments/run_grid.py --gpus 0 --ffhq-data ~/ofm_ffhq_data --variants plain newton
Ctrl-C (or SIGTERM) stops every job after it saves a checkpoint.
"""

import argparse
import itertools
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
DEFAULT_VARIANTS = ['plain', 'newton', 'plain+m0.01', 'newton+m0.01', 'plain+clipx10', 'newton+clipx10']
TRICKS = (('clipx', '--clip-grad-factor'), ('clip', '--clip-grad-norm'), ('tol', '--tolerance'),
          ('cgf', '--cg-forcing'), ('m', '--strong-convexity'))
DEFAULT_CG_FORCING = .5  # train.Config.cg_forcing


def variant_args(variant):
    method, *tricks = variant.split('+')
    args = ['--method', method]
    for trick in tricks:
        if trick == 'ihvcg':
            args.append('--ihv-cg')
            continue
        for prefix, flag in TRICKS:  # 'clipx' is checked before 'clip'
            if trick.startswith(prefix):
                value = trick[len(prefix):]
                float(value)  # validate
                args += [flag, value]
                break
        else:
            raise ValueError(f'Unknown trick {trick!r} in variant {variant!r}')
    return args


def run_name(variant):
    """train.py's directory name for a variant (method, then tol, cgf, ihvcg, m, clip, clipx in that order)."""
    method, *tricks = variant.split('+')
    values = {}
    for trick in tricks:
        if trick == 'ihvcg':
            continue
        for prefix, _ in TRICKS:
            if trick.startswith(prefix):
                values[prefix] = float(trick[len(prefix):])
                break
    default_tol = 1e-4 if method == 'newton' else .01  # train.DEFAULT_TOLERANCE
    name = method
    if 'tol' in values and values['tol'] != default_tol:
        name += f"+tol{values['tol']:g}"
    if 'cgf' in values and values['cgf'] != DEFAULT_CG_FORCING:
        name += f"+cgf{values['cgf']:g}"
    if 'ihvcg' in tricks:
        name += '+ihvcg'
    for prefix in ('m', 'clip', 'clipx'):
        if values.get(prefix):
            name += f'+{prefix}{values[prefix]:g}'
    return name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--variants', nargs='+', default=DEFAULT_VARIANTS)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--gpus', nargs='+', default=['0'], help='GPU indices (as nvidia-smi numbers them)')
    p.add_argument('--jobs-per-gpu', type=int, default=1)
    p.add_argument('--iterations', type=int, default=30000)
    p.add_argument('--ffhq-data', type=Path, help='Train on FFHQ latents from this directory (default: Eight Gaussians)')
    p.add_argument('--output', type=Path, help='Default: cc_experiments/runs/grid_toy or grid_ffhq')
    p.add_argument('--snapshot-every', type=int, default=5000, help='Checkpoint copies kept for newton_benchmark.py')
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--dry-run', action='store_true', help='Print the commands without running them')
    p.add_argument('--list', action='store_true', help='Print the numbered jobs')
    p.add_argument('--status', action='store_true', help='Show how many iterations each job has completed')
    p.add_argument('--train-args', metavar='VARIANT', help='Print the train.py arguments for VARIANT and exit')
    p.add_argument('--run-name', metavar='VARIANT', help="Print VARIANT's run directory name and exit")
    p.add_argument('extra', nargs=argparse.REMAINDER, help='Arguments after -- go to every train.py call')
    args = p.parse_args()
    if args.train_args or args.run_name:
        print(' '.join(variant_args(args.train_args)) if args.train_args else run_name(args.run_name))
        return
    extra = args.extra[1:] if args.extra[:1] == ['--'] else args.extra
    dataset = 'ffhq' if args.ffhq_data else 'toy'
    output = (args.output or HERE / 'runs' / f'grid_{dataset}').resolve()
    jobs = []
    for variant, seed in itertools.product(args.variants, args.seeds):
        command = [sys.executable, '-u', str(HERE / 'train.py'), *variant_args(variant), '--seed', str(seed),
                   '--device', args.device, '--iterations', str(args.iterations), '--output', str(output),
                   '--snapshot-every', str(args.snapshot_every), *extra]
        if args.ffhq_data:
            command += ['--ffhq-data', str(args.ffhq_data.expanduser().resolve())]
        jobs.append((f'{variant}_seed{seed}', command))
    if args.dry_run:
        for name, command in jobs:
            print(name, ':', ' '.join(command))
        return
    if args.list:
        for i, (name, _) in enumerate(jobs):
            print(i, name)
        print(f'{len(jobs)} jobs')
        return
    if args.status:
        for i, ((name, _), (variant, seed)) in enumerate(zip(jobs, itertools.product(args.variants, args.seeds))):
            profile = output / run_name(variant) / f'seed_{seed}' / 'profile.csv'
            done = 0
            if profile.exists():
                lines = profile.read_text().strip().splitlines()
                done = int(lines[-1].split(',', 1)[0]) + 1 if len(lines) > 1 else 0
            print(f'{i:3d} {name:28s} {done:6d}/{args.iterations}' + ('  done' if done >= args.iterations else ''))
        return

    (output / 'logs').mkdir(parents=True, exist_ok=True)
    slots = [gpu for gpu in args.gpus for _ in range(args.jobs_per_gpu)]
    running = {}  # process -> (name, gpu)
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True
        for process in running:
            process.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    queue = list(jobs)
    failed = []
    print(f'{len(jobs)} jobs on GPUs {args.gpus} ({args.jobs_per_gpu} per GPU) -> {output}', flush=True)
    while queue or running:
        for process, (name, gpu) in list(running.items()):
            if process.poll() is not None:
                del running[process]
                slots.append(gpu)
                status = 'finished' if process.returncode == 0 else f'FAILED ({process.returncode})'
                if process.returncode:
                    failed.append(name)
                print(f'{time.strftime("%F %T")} {name} {status}', flush=True)
        while queue and slots and not stopping:
            name, command = queue.pop(0)
            gpu = slots.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            env.setdefault('OMP_NUM_THREADS', '2')
            env.setdefault('MKL_NUM_THREADS', '2')
            log = (output / 'logs' / f'{name}.log').open('a')
            running[subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)] = (name, gpu)
            print(f'{time.strftime("%F %T")} {name} started on GPU {gpu}', flush=True)
        if stopping and not running:
            break
        time.sleep(5)
    print(f'Done. {len(failed)} failed: {failed}' if failed else 'Done.', flush=True)
    print(f'Compare: python cc_experiments/compare_results.py {output} --output {output}/comparison')
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
