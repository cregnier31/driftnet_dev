"""CPU continuation with homogeneous batches and common six-day evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler
import yaml
from train import Samples
from model import DriftNet

def main(cfg):
    t=cfg["training"]
    torch.manual_seed(t["seed"])
    rng=np.random.default_rng(t["seed"])
    base=Path(t["pretrained"])
    with np.load(base/"normalization.npz") as f:
        mean,std=f["mean"],f["std"]
    model=DriftNet(t["hidden"],36)
    model.load_state_dict(torch.load(base/"best.pt",map_location="cpu",weights_only=True))
    frames=[]
    for system,cache in cfg["caches"].items():
        df=pd.read_csv(Path(cache)/"index.csv")
        df["system"]=system
        if set(df.split)!={"train","val","test"}:
            raise ValueError(f"Missing partition: {system}")
        frames.append(df)
    index=pd.concat(frames,ignore_index=True)
    if (index.groupby("cycle").split.nunique()>1).any():
        raise ValueError("Inconsistent cycle partitions")
    systems=list(cfg["caches"])
    datasets={(s,p):Samples(index[(index.system==s)&(index.split==p)],mean,std) for s in systems for p in ("train","val","test")}
    out=Path(t["output"])
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.yaml").write_text(yaml.safe_dump(cfg))
    index.to_csv(out/"index.csv",index=False)
    np.savez(out/"normalization.npz",mean=mean,std=std)
    opt=torch.optim.Adam(model.parameters(),lr=t["lr"])
    def delta(b):
        model.steps=4*b["uv"].shape[1]
        return model(b["uv"],b["initial"],b["mask"],b["grid"])-b["target"]
    @torch.no_grad()
    def evaluate(split):
        model.eval()
        results={}
        for s in systems:
            sq=dist=None
            n=0
            for b in DataLoader(datasets[s,split],batch_size=t["batch_size"]):
                d=delta(b)
                a=d.square().sum(-1).sum(0).numpy()
                z=d.norm(dim=-1).sum(0).numpy()
                sq=a if sq is None else sq+a
                dist=z if dist is None else dist+z
                n+=len(d)
            sq,dist=sq/n,dist/n
            results[s]=dict(n=n,rmse_km=float(np.sqrt(sq.mean())),rmse_6d_km=float(np.sqrt(sq[:24].mean())),day6_km=float(dist[23]),mean_separation_km=dist.tolist())
            if len(dist)==36:
                results[s]["day9_km"]=float(dist[35])
        return results
    def score(v):
        return float(np.mean([x["rmse_6d_km"]**2 for x in v.values()]))
    def save_json(name,v):
        (out/name).write_text(json.dumps(v,indent=2))
    baseline=evaluate("val")
    save_json("baseline_validation.json",baseline)
    best=score(baseline)
    torch.save(model.state_dict(),out/"best.pt")
    print("Epoch 0 validation:",baseline,flush=True)
    history=[]
    batches=int(np.ceil(sum(len(datasets[s,"train"]) for s in systems)/(len(systems)*t["batch_size"])))
    for i in range(t["epochs"]):
        model.train()
        loaders={s:iter(DataLoader(datasets[s,"train"],batch_size=t["batch_size"],sampler=RandomSampler(datasets[s,"train"],replacement=True,num_samples=batches*t["batch_size"]))) for s in systems}
        order=np.repeat(systems,batches)
        rng.shuffle(order)
        total=0.
        for s in order:
            d=delta(next(loaders[s]))
            loss=d.square().sum(-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            total+=loss.item()
        val=evaluate("val")
        v=score(val)
        row=dict(epoch=i+1,train_mse_km2=total/len(order),val_mse_km2=v)
        row.update({f"val_{s}_rmse_6d_km":x["rmse_6d_km"] for s,x in val.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        torch.save(model.state_dict(),out/"last.pt")
        if v<best:
            best=v
            torch.save(model.state_dict(),out/"best.pt")
        print(row,flush=True)
    model.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True))
    save_json("metrics.json",evaluate("test"))
    model.load_state_dict(torch.load(base/"best.pt",map_location="cpu",weights_only=True))
    save_json("baseline_test.json",evaluate("test"))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="training/config_e04_cpu.yaml")
    a=p.parse_args()
    with open(a.config) as f:
        main(yaml.safe_load(f))
