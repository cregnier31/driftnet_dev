"""Compare matched coordinate exports; report coverage and paired skill."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions",required=True)
    p.add_argument("--parcels",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
    keys=["system","path","step"]
    d=pd.read_csv(a.predictions)
    q=pd.read_csv(a.parcels)
    m=d.merge(q,on=keys,how="inner",validate="one_to_one")
    if len(m)!=len(q): raise ValueError("Unmatched Parcels rows")
    rows=[]; curves=[]; tracks={}
    for (s,path),g in m.groupby(["system","path"]):
        g=g.sort_values("step")
        expected=d[(d.system==s)&(d.path==path)].step.sort_values().tolist()
        if g.step.tolist()!=expected or expected!=list(range(len(expected))):
            raise ValueError(f"Incomplete pair: {path}")
        ref=g[["ref_x_km","ref_y_km"]].to_numpy()
        drift=g[["drift_x_km","drift_y_km"]].to_numpy()
        parcels=g[["x_km","y_km"]].to_numpy()
        if not np.isfinite([ref,drift,parcels]).all() or not np.allclose([ref[0],drift[0],parcels[0]],0,atol=1e-5):
            raise ValueError("Invalid coordinates or release")
        ed=np.linalg.norm(drift-ref,axis=1)
        ep=np.linalg.norm(parcels-ref,axis=1)
        denom=np.cumsum(np.linalg.norm(np.diff(ref,axis=0),axis=1)).sum()
        row=dict(system=s,path=path,drift_ade=ed[1:].mean(),parcels_ade=ep[1:].mean(),
                 drift_fde=ed[-1],parcels_fde=ep[-1],
                 drift_mse=np.mean(ed[1:]**2),parcels_mse=np.mean(ep[1:]**2),
                 drift_liu=ed.sum()/denom if denom>1e-6 else np.nan,
                 parcels_liu=ep.sum()/denom if denom>1e-6 else np.nan)
        row["ade_gain_km"]=row["parcels_ade"]-row["drift_ade"]
        rows.append(row)
        curves.extend((s,path,i*6/24,x,y) for i,(x,y) in enumerate(zip(ed,ep)))
        tracks[s,path]=(ref,drift,parcels)
    if not rows: raise ValueError("No complete pairs")
    r=pd.DataFrame(rows); r.to_csv(out/"paired_metrics.csv",index=False)
    c=pd.DataFrame(curves,columns=["system","path","day","drift","parcels"])
    c.groupby(["system","day"])[["drift","parcels"]].mean().to_csv(out/"lead_time.csv")
    summary=r.groupby("system").mean(numeric_only=True)
    for name in ["drift","parcels"]:
        summary[name+"_rmse"]=np.sqrt(summary.pop(name+"_mse"))
    summary["ade_gain_pct"]=100*summary.ade_gain_km/summary.parcels_ade.replace(0,np.nan)
    summary["drift_win_pct"]=100*r.assign(win=r.ade_gain_km>0).groupby("system").win.mean()
    summary["paired_count"]=r.groupby("system").size()
    summary["test_count"]=d.groupby("system").path.nunique()
    summary=summary.reindex(sorted(d.system.unique()))
    summary["test_count"]=d.groupby("system").path.nunique()
    summary["paired_count"]=summary.paired_count.fillna(0).astype(int)
    summary["coverage_pct"]=100*summary.paired_count/summary.test_count
    summary.to_csv(out/"summary.csv")
    print(summary.to_string(),flush=True)
    for s,g in r.groupby("system"):
        lead=c[c.system==s].groupby("day")[["drift","parcels"]].mean()
        fig,ax=plt.subplots()
        lead.plot(ax=ax); ax.set(xlabel="Forecast day",ylabel="Mean separation (km)",title=f"{s}: {len(g)} matched trajectories")
        fig.tight_layout(); fig.savefig(out/f"{s}_lead_time.png",dpi=160); plt.close(fig)
        g=g.sort_values("ade_gain_km")
        examples=[("worst",g.iloc[0]),("median",g.iloc[len(g)//2]),("best",g.iloc[-1])]
        fig,axes=plt.subplots(1,3,figsize=(15,5))
        for ax,(label,row) in zip(axes,examples):
            ref,drift,parcels=tracks[s,row.path]
            for xy,name in [(ref,"Reference"),(drift,"DriftNet"),(parcels,"Parcels")]:
                ax.plot(xy[:,0],xy[:,1],label=name)
                ax.scatter(xy[::4,0],xy[::4,1],s=12)
            ax.set_aspect("equal",adjustable="datalim")
            ax.set(xlabel="East (km)",ylabel="North (km)",title=f"{label}: ADE gain {row.ade_gain_km:.2f} km")
            ax.legend()
        fig.suptitle(f"{s}: selected paired cases (daily markers)")
        fig.tight_layout(); fig.savefig(out/f"{s}_examples.png",dpi=160); plt.close(fig)

if __name__=="__main__":
    main()
