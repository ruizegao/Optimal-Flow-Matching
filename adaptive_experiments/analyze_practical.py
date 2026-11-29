"""Analyze paired OFM continuation runs at matched steps and elapsed budgets."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LABEL = {"original":"MLP + Retry","tight":"Tight fixed L-BFGS","selective":"AS-LBFGS time-scaled"}
COLOR = {"original":"#333333","tight":"#2e69a7","selective":"#a34c9b"}


def table(train, quality, arm_count):
    records, timings = [], []
    for seed, iterations in train.groupby("seed",sort=True):
        by_arm = {arm:g.sort_values("step") for arm,g in iterations.groupby("arm")}
        if len(by_arm) != arm_count:
            continue
        horizon = min(g.step.max() for g in by_arm.values())
        q = quality[(quality.seed==seed)&(quality.step<=horizon)]
        best_available = q.groupby("arm").elapsed_seconds.max()
        common_time = min(g.elapsed_seconds.max() for g in by_arm.values())
        if len(best_available)!=arm_count:
            continue
        matched_eval_step = max(k for k,n in q.groupby("step").arm.nunique().items() if n==arm_count)
        for arm,g in by_arm.items():
            q_arm = q[q.arm==arm].sort_values("step")
            final = q_arm[q_arm.step==matched_eval_step].iloc[-1]
            eligible = q_arm[q_arm.elapsed_seconds<=common_time]
            time_eval = eligible.iloc[-1]
            prefix = g[g.step<=horizon]
            timed = g[g.elapsed_seconds<=common_time]
            update = prefix.update_norm.dropna()
            records.append(dict(seed=seed,arm=arm,iterations=int(horizon),matched_evaluation_step=matched_eval_step,
               baseline_w2=q_arm.iloc[0].sliced_w2,matched_step_w2=final.sliced_w2,
               matched_step_elapsed=final.elapsed_seconds, common_seconds=common_time,
               matched_time_step=int(time_eval.step),matched_time_w2=time_eval.sliced_w2,
               matched_time_observed_seconds=time_eval.elapsed_seconds,
               completed_steps_by_time=int(timed.step.max()) if len(timed) else 0,
               matched_step_last25_loss=prefix.true_loss.tail(25).mean(),
               matched_time_last25_loss=timed.true_loss.tail(25).mean(),
               last25_outer_gradient=prefix.gradient_norm.tail(25).median(),
               spikes=int(prefix.spike.sum()),max_loss=prefix.true_loss.max(),
               update_norm_max=update.max(),max_residual=prefix.residual_max.max(),
               retries=prefix.retry_count.sum(min_count=1),unresolved=prefix.unresolved.sum(min_count=1),
               above_common_residual_gate=int(prefix.residual_above_common_gate.sum()),
               eligible_rows=int(prefix.eligible.sum()), amortizer_targets=int(prefix.amortizer_targets.sum())))
            timings.append(dict(seed=seed,arm=arm,steps=int(horizon),total_seconds=prefix.iteration_seconds.sum(),
               median_iteration_seconds=prefix.iteration_seconds.median(),
               inverse_seconds=prefix.inverse_seconds.sum(),inverse_fraction=prefix.inverse_seconds.sum()/prefix.iteration_seconds.sum(),
               assessment_seconds=prefix.assessment_seconds.sum(),median_closures=prefix.closure_evaluations.median(),
               median_iterations=prefix.optimizer_iterations.median(),median_gradient_rows=prefix.gradient_samples.median()))
    return pd.DataFrame(records),pd.DataFrame(timings)


def plots(directory,train,quality):
    directory.mkdir(exist_ok=False)
    def save(fig,stem):
        for extension in ("png","pdf"):
            fig.savefig(directory/f"{stem}.{extension}",dpi=220)
        plt.close(fig)
    seeds = list(sorted(train.seed.unique()))
    fig,axs=plt.subplots(len(seeds),2,figsize=(10,3.2*len(seeds)),squeeze=False,layout="constrained")
    for i,seed in enumerate(seeds):
        for arm,g in train[train.seed==seed].groupby("arm"):
            g=g.sort_values("step")
            loss=g.true_loss.rolling(25,min_periods=1).mean()
            for j,x in enumerate(("step","elapsed_seconds")):
                axs[i,j].plot(g[x],loss,color=COLOR[arm],label=LABEL[arm],linewidth=1.1)
        for j,x in enumerate(("Training iteration","Synchronized training time (s)")):
            axs[i,j].set(xlabel=x,ylabel="True OFM loss · trailing mean over 25",title=f"Seed {seed}")
            axs[i,j].grid(alpha=.2)
    axs[0,0].legend(fontsize=8)
    save(fig,"gaussian-training-loss")
    fig,axs=plt.subplots(len(seeds),2,figsize=(10,3.2*len(seeds)),squeeze=False,layout="constrained")
    for i,seed in enumerate(seeds):
        for arm,g in quality[quality.seed==seed].groupby("arm"):
            g=g.sort_values("step")
            for j,x in enumerate(("step","elapsed_seconds")):
                axs[i,j].plot(g[x],g.sliced_w2,marker=".",markersize=4,color=COLOR[arm],label=LABEL[arm])
        for j,x in enumerate(("Training iteration","Synchronized training time (s)")):
            axs[i,j].set(xlabel=x,ylabel="Held-out sliced W2",title=f"Seed {seed}")
            axs[i,j].grid(alpha=.2)
    axs[0,0].legend(fontsize=8)
    save(fig,"gaussian-transport-quality")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    train=pd.read_json(args.run/"training.jsonl",lines=True)
    quality=pd.read_json(args.run/"quality.jsonl",lines=True)
    config=json.loads((args.run/"config.json").read_text())
    summary, timings=table(train,quality,len(config["arms"]))
    summary.to_csv(args.run/"matched-summary.csv",index=False,mode="x")
    timings.to_csv(args.run/"training-cost.csv",index=False,mode="x")
    plots(args.run/"figures",train,quality)


if __name__=="__main__":
    main()
