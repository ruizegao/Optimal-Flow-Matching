"""Report accuracy and work for the two genuine FFHQ paired batches."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analyze_practical import COLOR, LABEL


def analyze(run, refresh_figures=False):
    records=[]
    with (run/"measurements.jsonl").open() as stream:
        for line in stream:
            record=json.loads(line)
            work,rows=record["work"],record["rows"]
            def max_finite(metric):
                values=[r[metric] for r in rows if r.get(metric) is not None and np.isfinite(r[metric])]
                return max(values,default=None)
            records.append(dict(seed=record["seed"],arm=record["arm"],rows=len(rows),
                accepted=sum(r["reference_accepted"] for r in rows),
                gradient_pair_count=work["gradient_pair_count"],gradient_scope=work["gradient_scope"],
                relative_batch_gradient=work.get("gradient_relative_l2"),
                max_residual=max_finite("residual_l2"),max_inverse_error=max_finite("solution_error_l2"),
                max_velocity_error=max_finite("stabilized_velocity_vector_error_l2"),
                max_relative_row_gradient=max_finite("gradient_relative_l2"),
                closure_evaluations=work.get("closure_evaluations"),gradient_rows=work.get("gradient_samples"),
                inverse_seconds=work["end_to_end_seconds"],diagnostic_seconds=work["diagnostic_seconds"],
                unresolved=work.get("unresolved"),nonfinite=work["nonfinite_or_missing_rows"],
                assessment_seconds=work.get("assessment_and_management_seconds"),
                refinement_gradient_rows=work.get("refinement",{}).get("gradient_samples")))
    table=pd.DataFrame(records)
    if not refresh_figures:
        table.to_csv(run/"summary.csv",index=False,mode="x")
    path=run/"figures"
    path.mkdir(exist_ok=refresh_figures)
    fig,ax=plt.subplots(1,2,figsize=(9,4.1),layout="constrained")
    marks = {"original": (100, "none", 1.8), "tight": (42, COLOR["tight"], 1.2),
             "selective": (45, COLOR["selective"], 1.2)}
    for i,x in enumerate(("gradient_rows","inverse_seconds")):
        annotated = set()
        for arm in ("original","tight","selective"):
            g = table[table.arm == arm]
            finite=g[(g[x]>0)&(g.relative_batch_gradient>0)&g.relative_batch_gradient.notna()]
            size,fill,line=marks[arm]
            ax[i].scatter(finite[x],finite.relative_batch_gradient,s=size,facecolors=fill,
                          edgecolors=COLOR[arm],linewidths=line,label=f"{LABEL[arm]} ({len(finite)}/{len(g)})")
            for row in finite.itertuples():
                point=(getattr(row,x),row.relative_batch_gradient)
                # Baseline and fixed tolerance coincide on the capped batch.
                label_key=(row.seed,round(row.relative_batch_gradient,6))
                if label_key in annotated:
                    continue
                annotated.add(label_key)
                right=row.seed==9702
                ax[i].annotate(str(row.seed),point,xytext=(-7 if right else 5,5),
                               textcoords="offset points",ha="right" if right else "left",fontsize=8)
    for a,x in zip(ax,("Gradient-row evaluations per batch","Synchronized inverse time (s)")):
        a.set(xlabel=x,ylabel="Relative paired aggregate gradient error",xscale="log",yscale="log")
        a.grid(alpha=.2)
        a.legend(fontsize=7)
    fig.suptitle("Genuine FFHQ held-out latent batches · two rows per seed")
    for ext in ("png","pdf"):
        fig.savefig(path/f"ffhq-accuracy-cost.{ext}",dpi=220)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--refresh-figures",action="store_true")
    args=parser.parse_args()
    analyze(args.run,args.refresh_figures)


if __name__=="__main__":
    main()
