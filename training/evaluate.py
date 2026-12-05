"""Evaluate a saved DriftNet run against stationary persistence on CPU."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from train import Samples
from model import DriftNet

def main(run):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg = yaml.safe_load((run/"config.yaml").read_text())
    rows = pd.read_csv(Path(cfg["data"]["cache"])/"index.csv")
    rows = rows[rows.split=="test"].reset_index(drop=True)
    if rows.empty:
        raise ValueError("Empty test split")
    with np.load(run/"normalization.npz") as f:
        mean, std = f["mean"], f["std"]
    model = DriftNet(cfg["training"]["hidden"], cfg["source"]["steps"])
    model.load_state_dict(torch.load(run/"best.pt", map_location="cpu", weights_only=True))
    model.eval()
    preds, targets = [], []
    with torch.inference_mode():
        for b in DataLoader(Samples(rows,mean,std),batch_size=cfg["training"]["batch_size"]):
            preds.append(model(b["uv"],b["initial"],b["mask"],b["grid"]).numpy())
            targets.append(b["target"].numpy())
    p,y = np.concatenate(preds),np.concatenate(targets)
    e = np.linalg.norm(p-y,axis=-1)
    base = np.linalg.norm(y,axis=-1)
    hours = np.arange(1,y.shape[1]+1)*cfg["source"]["step_hours"]
    a,b = e.mean(0),base.mean(0)
    skill = np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
    skill = 1-skill
    out = run/"evaluation"
    out.mkdir(exist_ok=True)
    table = pd.DataFrame(dict(lead_hours=hours,driftnet_km=a,persistence_km=b,relative_skill=skill))
    table.to_csv(out/"leadtime.csv",index=False)
    metrics = dict(n_test=len(rows),driftnet_rmse_km=float(np.sqrt((e**2).mean())),
                   persistence_rmse_km=float(np.sqrt((base**2).mean())),
                   driftnet_day9_km=float(a[-1]),persistence_day9_km=float(b[-1]))
    (out/"evaluation_metrics.json").write_text(json.dumps(metrics,indent=2))
    records = []
    for i,row in rows.iterrows():
        for j,h in enumerate(hours):
            records.append(dict(cycle=row.cycle,particle_id=row.particle_id,lead_hours=int(h),
                                pred_x_km=p[i,j,0],pred_y_km=p[i,j,1],
                                target_x_km=y[i,j,0],target_y_km=y[i,j,1]))
    pd.DataFrame(records).to_parquet(out/"predictions.parquet",index=False)
    fig,ax=plt.subplots()
    ax.plot(hours/24,a,label="DriftNet")
    ax.plot(hours/24,b,label="Persistence")
    ax.set(xlabel="Lead time (days)",ylabel="Mean separation (km)")
    ax.legend(); ax.grid(alpha=.3)
    fig.savefig(out/"separation_vs_leadtime.png",dpi=150,bbox_inches="tight")
    plt.close(fig)
    fig,ax=plt.subplots()
    ax.plot(hours/24,100*skill)
    ax.axhline(0,color="gray",linestyle="--")
    ax.set(xlabel="Lead time (days)",ylabel="Relative persistence skill (%)")
    fig.savefig(out/"skill_score_vs_leadtime.png",dpi=150,bbox_inches="tight")
    plt.close(fig)
    fig,ax=plt.subplots()
    ax.scatter(base[:,-1],np.linalg.norm(p[:,-1],axis=-1))
    lim=max(float(base[:,-1].max()),float(np.linalg.norm(p[:,-1],axis=-1).max()),1)
    ax.plot([0,lim],[0,lim],"--",color="gray")
    ax.set(xlabel="Reference final displacement (km)",ylabel="Predicted final displacement (km)")
    fig.savefig(out/"displacement_scatter.png",dpi=150,bbox_inches="tight")
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,8))
    for i,ax in enumerate(axes.flat):
        if i>=len(rows):
            ax.set_visible(False); continue
        for arr,label in [(y,"OceanParcels"),(p,"DriftNet")]:
            xy=np.vstack(([0,0],arr[i]))
            ax.plot(xy[:,0],xy[:,1],label=label)
        ax.scatter(0,0,label="Persistence",marker="x")
        ax.set_title(str(rows.iloc[i].particle_id))
        ax.set(xlabel="East (km)",ylabel="North (km)")
        ax.set_aspect("equal",adjustable="datalim")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"trajectory_comparison.png",dpi=150)
    plt.close(fig)
    print(json.dumps(metrics,indent=2))
    print(table.iloc[3::4].to_string(index=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("training/runs/glo12_cpu"))
    main(parser.parse_args().run)
