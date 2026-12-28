"""E38: evaluate existing paper2025 checkpoints; no optimization or retraining."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from benchmark import ADTSamples, make_model, truncate, quantities, origin
from train import Samples
from probabilistic_metrics import marginal_metrics


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(df, keys):
    cols = [c for c in df.columns if c not in {"system","path","cycle","particle_id","lead_hours","mean_x_km","mean_y_km","target_x_km","target_y_km"}]
    groups = df.groupby(keys,sort=True)
    z = groups[cols].mean()
    z["n_positions"] = groups.size()
    z["rmse_km"] = np.sqrt(z["squared_error_km2"])
    z["rms_spread_km"] = np.sqrt(z["spread_variance_km2"])
    z["spread_error_ratio"] = z.rms_spread_km / z.rmse_km.replace(0,np.nan)
    return z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True,help="Original benchmark run directory")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--split",choices=["val","test"],default="val")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--max-tracks-per-system",type=int,help="Pilot only; not a full benchmark")
    parser.add_argument("--examples",type=int,default=1,help="Saved maps per system")
    parser.add_argument("--log-every",type=int,default=20)
    parser.add_argument("--normalization",type=Path,help="Override only with original velocity normalization")
    a = parser.parse_args()
    if a.batch_size<=0 or a.log_every<=0 or a.examples<0 or (a.max_tracks_per_system is not None and a.max_tracks_per_system<=0):
        parser.error("Invalid batch size, logging, examples or pilot size")
    run = a.run
    args = json.loads((run/"args.json").read_text())
    model_args = SimpleNamespace(**args)
    mode = args.get("adt_mode","none")
    if args["method"]!="paper2025" or mode not in ("none","persistent","daily"):
        raise ValueError("E38 supports paper2025 velocity-only and ADT models")
    days = args.get("days",6)
    cfg = yaml.safe_load(Path(args["config"]).read_text())
    torch.set_num_threads(cfg["training"].get("threads",4))
    norm = a.normalization or Path(cfg["training"]["baseline_pretrained"])/"normalization.npz"
    with np.load(norm) as f:
        mean,std = f["mean"],f["std"]
    if mean.size!=2 or std.size!=2 or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
        raise ValueError("Invalid velocity normalization")
    index_path = run/"index.csv"
    idx = pd.read_csv(index_path)
    if idx.duplicated(["system","path"]).any() or idx.groupby("cycle").split.nunique().gt(1).any():
        raise ValueError("Duplicate paths or cycle leakage in saved index")
    idx = idx[idx.split==a.split]
    if idx.empty or set(idx.system)!=set(cfg["caches"]):
        raise ValueError("Missing systems or split")
    sat_norm = run/"adt_normalization.npz"
    if mode!="none":
        with np.load(sat_norm) as f:
            am,ast = f["mean"],f["std"]
        if am.size!=1 or ast.size!=1 or not np.isfinite(am).all() or not np.isfinite(ast).all() or (ast<=0).any():
            raise ValueError("Invalid saved ADT normalization")
        am,ast = am.reshape(1,1,1,1),ast.reshape(1,1,1,1)
    net = make_model(model_args).to(a.device)
    checkpoint = run/"best.pt"
    net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    net.eval()
    out = a.output
    out.mkdir(parents=True,exist_ok=False)
    metadata = dict(run=str(run),split=a.split,days=days,pilot=a.max_tracks_per_system is not None,
                    max_tracks_per_system=a.max_tracks_per_system,checkpoint_sha256=digest(checkpoint),
                    index_sha256=digest(index_path),velocity_normalization=str(norm),
                    velocity_normalization_sha256=digest(norm),
                    adt_normalization_sha256=digest(sat_norm) if mode!="none" else None,
                    original_args=args, nll_floor=1e-12,
                    support="nearest geometric cell; dry/outside count as misses",
                    normalization_warning="Verify velocity normalization has not changed since original training.")
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
    csv_path = out/"position_metrics.csv"
    det = []
    with torch.inference_mode():
        for system in cfg["caches"]:
            rows = idx[idx.system==system].reset_index(drop=True)
            if a.max_tracks_per_system is not None:
                rows = rows.iloc[:a.max_tracks_per_system]
            ds = (Samples(rows,mean,std) if mode=="none" else
                  ADTSamples(rows,mean,std,args.get("adt_root","training/cache_aviso"),system,mode,am,ast))
            offset = 0
            print(f"{a.split} {system}: {len(ds)} tracks",flush=True)
            for batch_no,b in enumerate(DataLoader(ds,batch_size=a.batch_size),1):
                b = truncate(b,days)
                d = {k:v.to(a.device) for k,v in b.items()}
                pred,pdf = net(d["uv"],d["initial"],d["mask"],d["grid"],return_pdf=True)
                pred,pdf = pred.cpu(),pdf.cpu()
                sep,liu,valid = quantities(pred,b["target"],origin(b))
                records = []
                for i in range(len(pred)):
                    row = rows.iloc[offset+i]
                    grid,mask,target = (b[k][i].numpy() for k in ("grid","mask","target"))
                    m = marginal_metrics(pdf[i].numpy(),grid,mask,target)
                    if not np.allclose(pred[i].numpy(),np.column_stack([m["mean_x_km"],m["mean_y_km"]]),atol=2e-3,rtol=1e-5):
                        raise RuntimeError("Probability expectation disagrees with model prediction")
                    frame = pd.DataFrame(m)
                    frame.insert(0,"lead_hours",np.arange(1,4*days+1)*6)
                    frame["system"],frame["path"],frame["cycle"],frame["particle_id"] = system,row.path,row.cycle,row.particle_id
                    frame["target_x_km"],frame["target_y_km"] = target.T
                    records.append(frame)
                    q = float(liu[i]) if valid[i] else np.nan
                    det.append(dict(system=system,path=row.path,fde_km=float(sep[i,-1]),ade_km=float(sep[i].mean()),
                                    mse_km2=float(sep[i].square().mean()),liu_error=q,liu_skill=max(0,1-q) if valid[i] else np.nan))
                    if offset+i<a.examples:
                        np.savez_compressed(out/f"example_{system}_{offset+i:03d}.npz",pdf=pdf[i].numpy(),grid=grid,
                                            mask=mask,target=target,mean=pred[i].numpy())
                pd.concat(records,ignore_index=True).to_csv(csv_path,mode="a",header=not csv_path.exists(),index=False)
                offset += len(pred)
                if batch_no==1 or batch_no%a.log_every==0 or offset==len(ds):
                    print(f"{system}: {offset}/{len(ds)} ({100*offset/len(ds):.1f}%)",flush=True)
    df = pd.read_csv(csv_path)
    # pandas parses booleans from the generated CSV; explicitly cast for aggregation.
    summarize(df,["system","lead_hours"]).to_csv(out/"leadtime.csv")
    summarize(df,["system"]).to_csv(out/"probabilistic_summary.csv")
    det = pd.DataFrame(det)
    original_path = run/f"{a.split}_trajectories.csv"
    if original_path.exists():
        original = pd.read_csv(original_path)
        keys = ["system","path"]
        cols = ["fde_km","ade_km","mse_km2"]
        joined = det.merge(original[keys+cols],on=keys,how="left",validate="one_to_one",suffixes=("","_original"),indicator=True)
        if (joined._merge!="both").any() or (a.max_tracks_per_system is None and len(joined)!=len(original)):
            raise ValueError("Original benchmark keys differ")
        for col in cols:
            if not np.allclose(joined[col],joined[col+"_original"],atol=0.01,rtol=1e-4):
                raise ValueError(f"Original benchmark {col} differs; check normalization/cache/checkpoint")
        metadata["original_trajectory_check"]="passed"
    else:
        metadata["original_trajectory_check"]="unavailable"
    det.to_csv(out/"deterministic_trajectories.csv",index=False)
    summary = det.groupby("system")[["fde_km","ade_km","mse_km2","liu_error","liu_skill"]].mean()
    summary["rmse_km"] = np.sqrt(summary.pop("mse_km2"))
    summary.to_csv(out/"deterministic_summary.csv")
    metadata["completed"]=True
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
    print(summary.to_string(),flush=True)
    print(f"Completed: {out}",flush=True)


if __name__=="__main__":
    main()
