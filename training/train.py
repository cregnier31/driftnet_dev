"""Train and evaluate the cached GLO12 baseline."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
import yaml
from model import DriftNet

class Samples(Dataset):
    def __init__(self,rows,mean,std):
        self.paths=rows.path.tolist()
        self.mean=mean
        self.std=std
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        with np.load(self.paths[i]) as f:
            a={k:f[k] for k in f.files}
        a["uv"]=np.where(a["mask"][None,None],(a["uv"]-self.mean)/self.std,0).astype("float32")
        return {k:torch.from_numpy(v) for k,v in a.items()}

def stats(rows):
    sums=np.zeros(2); squares=np.zeros(2); n=0
    for path in rows.path:
        with np.load(path) as f:
            x=f["uv"][:,:,f["mask"]].transpose(1,0,2).reshape(2,-1).astype("float64")
        sums+=x.sum(1); squares+=(x*x).sum(1); n+=x.shape[1]
    mean=sums/n
    std=np.sqrt(np.maximum(squares/n-mean**2,1e-8))
    return mean.reshape(1,2,1,1),std.reshape(1,2,1,1)

def epoch(model,loader,device,opt=None):
    model.train(opt is not None)
    loss_sum=0.; count=0; dist=None
    with torch.set_grad_enabled(opt is not None):
        for batch in loader:
            b={k:v.to(device) for k,v in batch.items()}
            pred=model(b["uv"],b["initial"],b["mask"],b["grid"])
            delta=pred-b["target"]
            loss=delta.square().sum(-1).mean()
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            n=len(pred); count+=n; loss_sum+=loss.item()*n
            d=delta.detach().norm(dim=-1).sum(0).cpu().numpy()
            dist=d if dist is None else dist+d
    return loss_sum/count, (dist/count).tolist()

def main(cfg):
    t=cfg["training"]
    torch.manual_seed(t["seed"])
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    index=pd.read_csv(Path(cfg["data"]["cache"])/"index.csv")
    train=index[index.split=="train"]
    mean,std=stats(train)
    loaders={s:DataLoader(Samples(index[index.split==s],mean,std),batch_size=t["batch_size"],shuffle=s=="train") for s in ("train","val","test")}
    model=DriftNet(t["hidden"],cfg["source"]["steps"]).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=t["lr"])
    out=Path(t["output"]); out.mkdir(parents=True,exist_ok=True)
    (out/"config.yaml").write_text(yaml.safe_dump(cfg))
    np.savez(out/"normalization.npz",mean=mean,std=std)
    best=float("inf"); history=[]
    for i in range(t["epochs"]):
        train_loss,_=epoch(model,loaders["train"],device,opt)
        val_loss,_=epoch(model,loaders["val"],device)
        history.append(dict(epoch=i+1,train_mse_km2=train_loss,val_mse_km2=val_loss))
        pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        torch.save(model.state_dict(),out/"last.pt")
        if val_loss<best:
            best=val_loss
            torch.save(model.state_dict(),out/"best.pt")
        print(history[-1],flush=True)
    model.load_state_dict(torch.load(out/"best.pt",map_location=device,weights_only=True))
    loss,dist=epoch(model,loaders["test"],device)
    (out/"metrics.json").write_text(json.dumps(dict(mse_km2=loss,mean_separation_km=dist),indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="training/config.yaml")
    args=p.parse_args()
    with open(args.config) as f: main(yaml.safe_load(f))
