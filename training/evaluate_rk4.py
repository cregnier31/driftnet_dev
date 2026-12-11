"""Evaluate independently generated RK4/Ocean Parcels tracks aligned to cache paths.
CSV columns: system,path,step,x_km,y_km; steps 1..24, local cache coordinates.
This does not generate advection tracks or establish their independence.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from benchmark import quantities, summarize

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='training/config_e05_oceanix_cpu.yaml'); p.add_argument('--tracks',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    cfg=yaml.safe_load(Path(a.config).read_text()); tracks=pd.read_csv(a.tracks); groups=tracks.groupby(['system','path']); rows=[]
    for s,c in cfg['caches'].items():
        idx=pd.read_csv(Path(c)/'index.csv'); idx=idx[idx.split=='test']
        for path in idx.path:
            g=groups.get_group((s,path)).sort_values('step'); g=g[g.step.between(1,24)]
            if g.step.tolist()!=list(range(1,25)): raise ValueError(f'Incomplete or duplicate steps: {s} {path}')
            with np.load(path) as f:
                target=torch.tensor(f['target'][:24],dtype=torch.float32)[None]; grid=torch.tensor(f['grid'],dtype=torch.float32).reshape(2,-1); initial=torch.tensor(f['initial'],dtype=torch.float32).flatten(); start=(grid@initial/initial.sum())[None]
            pred=torch.tensor(g[['x_km','y_km']].to_numpy(),dtype=torch.float32)[None]
            if not torch.isfinite(pred).all(): raise ValueError(f'Nonfinite RK4 positions: {path}')
            d,l,v=quantities(pred,target,start); x=d[0]; q=float(l[0]) if v[0] else float('nan'); rows.append(dict(system=s,path=path,fde_km=float(x[-1]),ade_km=float(x.mean()),mse_km2=float(x.square().mean()),liu_error=q,liu_skill=max(0,1-q) if v[0] else float('nan'),**{f'd{i+1:02d}_km':float(z) for i,z in enumerate(x)}))
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False); df=pd.DataFrame(rows); df.to_csv(out/'test_trajectories.csv',index=False); summarize(df).to_csv(out/'test_summary.csv')
if __name__=='__main__': main()