"""Export paired local-km coordinates from a saved benchmark run."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from benchmark import make_model, predict, truncate
from train import Samples

@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    a=p.parse_args()
    run=Path(a.run)
    opts=SimpleNamespace(**json.loads((run/"args.json").read_text()))
    cfg=yaml.safe_load(Path(opts.config).read_text())
    torch.set_num_threads(cfg["training"].get("threads",4))
    with np.load(Path(cfg["training"]["baseline_pretrained"])/"normalization.npz") as f:
        mean,std=f["mean"],f["std"]
    idx=pd.read_csv(run/"index.csv")
    idx=idx[idx.split=="test"]
    if idx.empty or idx.duplicated(["system","path"]).any():
        raise ValueError("Empty or duplicate test cases")
    net=make_model(opts).to(a.device)
    net.load_state_dict(torch.load(run/"best.pt",map_location="cpu",weights_only=True))
    net.eval()
    rows=[]
    for system,g in idx.groupby("system",sort=False):
        ds=Samples(g,mean,std)
        offset=0
        for batch in DataLoader(ds,batch_size=4):
            batch=truncate(batch,opts.days)
            pred=predict(net,{k:v.to(a.device) for k,v in batch.items()}).cpu().numpy()
            ref=batch["target"].numpy()
            if pred.shape!=ref.shape or not np.isfinite(pred).all() or not np.isfinite(ref).all():
                raise ValueError("Invalid predicted/reference coordinates")
            for i,(x,y) in enumerate(zip(pred,ref)):
                for step,(pp,rr) in enumerate(zip(np.vstack(([0,0],x)),np.vstack(([0,0],y)))):
                    rows.append((system,ds.paths[offset+i],step,*pp,*rr))
            offset+=len(pred)
        print(system,offset,flush=True)
    out=Path(a.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows,columns=["system","path","step","drift_x_km","drift_y_km","ref_x_km","ref_y_km"]).to_csv(out,index=False)

if __name__=="__main__":
    main()
