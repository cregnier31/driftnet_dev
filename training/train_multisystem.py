"""Continue GLO12 pretraining on multiple regular-grid systems."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
import yaml
from train import Samples, epoch
from model import DriftNet

def main(cfg):
    t=cfg["training"]
    torch.manual_seed(t["seed"])
    device=torch.device("cpu")
    base=Path(t["pretrained"])
    with np.load(base/"normalization.npz") as f:
        mean,std=f["mean"],f["std"]
    model=DriftNet(t["hidden"],36).to(device)
    model.load_state_dict(torch.load(base/"best.pt",map_location=device,weights_only=True))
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
    train=index[index.split=="train"].reset_index(drop=True)
    counts=train.system.value_counts()
    weights=train.system.map(1/counts).to_numpy()
    sampler=WeightedRandomSampler(torch.as_tensor(weights,dtype=torch.double),len(train),replacement=True)
    loader=DataLoader(Samples(train,mean,std),batch_size=t["batch_size"],sampler=sampler)
    loaders={(system,split):DataLoader(Samples(index[(index.system==system)&(index.split==split)],mean,std),batch_size=t["batch_size"]) for system in cfg["caches"] for split in ("val","test")}
    out=Path(t["output"])
    out.mkdir(parents=True,exist_ok=False)
    (out/"config.yaml").write_text(yaml.safe_dump(cfg))
    np.savez(out/"normalization.npz",mean=mean,std=std)
    index.to_csv(out/"index.csv",index=False)
    opt=torch.optim.Adam(model.parameters(),lr=t["lr"])
    def evaluate(split):
        results={}
        for system in cfg["caches"]:
            loss,dist=epoch(model,loaders[system,split],device)
            results[system]={"mse_km2":loss,"rmse_km":loss**0.5,"mean_separation_km":dist,"day9_km":dist[-1]}
        return results
    baseline=evaluate("val")
    (out/"baseline_validation.json").write_text(json.dumps(baseline,indent=2))
    best=float(np.mean([v["mse_km2"] for v in baseline.values()]))
    torch.save(model.state_dict(),out/"best.pt")
    history=[]
    print("Epoch 0 validation:",{k:v["rmse_km"] for k,v in baseline.items()},flush=True)
    for i in range(t["epochs"]):
        train_loss,_=epoch(model,loader,device,opt)
        val=evaluate("val")
        score=float(np.mean([v["mse_km2"] for v in val.values()]))
        row=dict(epoch=i+1,train_mse_km2=train_loss,val_mse_km2=score)
        row.update({f"val_{k}_rmse_km":v["rmse_km"] for k,v in val.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        torch.save(model.state_dict(),out/"last.pt")
        if score<best:
            best=score
            torch.save(model.state_dict(),out/"best.pt")
        print(row,flush=True)
    model.load_state_dict(torch.load(out/"best.pt",map_location=device,weights_only=True))
    (out/"metrics.json").write_text(json.dumps(evaluate("test"),indent=2))
    model.load_state_dict(torch.load(base/"best.pt",map_location=device,weights_only=True))
    (out/"baseline_test.json").write_text(json.dumps(evaluate("test"),indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="training/config_multisystem_cpu.yaml")
    args=p.parse_args()
    with open(args.config) as f:
        main(yaml.safe_load(f))
