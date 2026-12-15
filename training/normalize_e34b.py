from pathlib import Path
import numpy as np
import pandas as pd
import yaml

def main():
    cfg=yaml.safe_load(Path("training/config_e34b_multisystem.yaml").read_text())
    sums=np.zeros(2); squares=np.zeros(2); n=0
    for system,cache in cfg["caches"].items():
        idx=pd.read_csv(Path(cache)/"index.csv")
        for path in idx.loc[idx.split=="train","path"]:
            with np.load(path) as f:
                uv=f["uv"][:6].astype("float64")
                v=uv[:,:,f["mask"].astype(bool)]
                if not np.isfinite(v).all(): raise ValueError(path)
                sums+=v.sum(axis=(0,2)); squares+=(v*v).sum(axis=(0,2))
                n+=v.shape[0]*v.shape[2]
        print(system,n,flush=True)
    mean=sums/n; std=np.sqrt(np.maximum(squares/n-mean**2,1e-8))
    out=Path(cfg["training"]["baseline_pretrained"])
    out.mkdir(exist_ok=False)
    np.savez(out/"normalization.npz",mean=mean.reshape(1,2,1,1),std=std.reshape(1,2,1,1))
    print(mean,std)
if __name__=="__main__": main()
