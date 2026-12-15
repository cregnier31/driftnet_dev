"""Read existing histories and publish TensorBoard scalars without retraining."""
import argparse
import json
import math
import time
from pathlib import Path
import pandas as pd
from torch.utils.tensorboard import SummaryWriter

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",nargs="+",required=True)
    p.add_argument("--refresh",type=float,default=10)
    a=p.parse_args()
    if a.refresh<=0: p.error("refresh must be positive")
    writers={}
    seen={}
    try:
        while True:
            for name in a.runs:
                run=Path(name)
                try:
                    cfg=json.loads((run/"args.json").read_text())
                    df=pd.read_csv(run/"history.csv")
                except (FileNotFoundError,pd.errors.EmptyDataError,pd.errors.ParserError,json.JSONDecodeError):
                    continue
                if name not in writers:
                    # A separate session directory avoids duplicate steps on restart.
                    dest=run/"tensorboard"/str(time.time_ns())
                    writers[name]=SummaryWriter(str(dest))
                    seen[name]=set()
                    print(f"{run.name}: {cfg.get('loss')} -> {dest}",flush=True)
                w=writers[name]
                for _,row in df.sort_values("epoch").iterrows():
                    if not math.isfinite(row["epoch"]) or not math.isfinite(row["val_mse_km2"]): continue
                    epoch=int(row["epoch"])
                    if epoch in seen[name]: continue
                    mse=float(row["val_mse_km2"])
                    if mse<0: continue
                    w.add_scalar("validation/RMSE_km",math.sqrt(mse),epoch)
                    w.add_scalar("validation/MSE_km2",mse,epoch)
                    if "train_mse_km2" in row and math.isfinite(row["train_mse_km2"]) and row["train_mse_km2"]>=0:
                        w.add_scalar("training/RMSE_km",math.sqrt(row["train_mse_km2"]),epoch)
                        w.add_scalar("generalization/RMSE_gap_online_km",math.sqrt(mse)-math.sqrt(row["train_mse_km2"]),epoch)
                    for col,tag in {"train_liu_error":"training/Liu_error","train_objective":"training/objective","val_liu_error":"validation/Liu_error","val_ade_km":"validation/ADE_km","val_fde_km":"validation/FDE_km","learning_rate":"optimizer/learning_rate","epoch_seconds":"performance/epoch_seconds"}.items():
                        value=row.get(col,float("nan"))
                        if math.isfinite(value): w.add_scalar(tag,value,epoch)
                    for system in ("GLO12","GLO36","GLONET","GLOW"):
                        for metric in ("mse_km2","ade_km","fde_km","liu_error","liu_skill"):
                            value=row.get(f"val_{system}_{metric}",float("nan"))
                            if math.isfinite(value):
                                w.add_scalar(f"systems/{system}/{metric}",value,epoch)
                                if metric=="mse_km2" and value>=0: w.add_scalar(f"systems/{system}/rmse_km",math.sqrt(value),epoch)
                    obj=row.get("val_objective",float("nan"))
                    if math.isfinite(obj):
                        kind=cfg.get("loss","unknown")
                        w.add_scalar("objective/"+kind,obj,epoch)
                        if kind in ("paper2025","paper2025_normalized") and not math.isfinite(row.get("val_liu_error",float("nan"))):
                            scale=cfg.get("scale",25) if kind.endswith("normalized") else 1
                            liu=(obj-.6*mse/scale**2)/.4
                            w.add_scalar("validation/Liu_error_inferred",liu,epoch)
                    seen[name].add(epoch)
                w.flush()
            time.sleep(a.refresh)
    except KeyboardInterrupt:
        pass
    finally:
        for w in writers.values(): w.close()

if __name__=="__main__":
    main()
