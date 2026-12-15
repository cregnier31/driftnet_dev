"""Prepare GlobCurrent six-day cache using existing patch geometry and splits."""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from source import patch

ROOT=Path("/scratch/cregnier/DATA/CURRENTS/GLOBCURRENT")
OUT=Path("training/cache_globcurrent_annual")
def main():
    tr=pd.read_parquet("training/manifests/globcurrent_trajectories_6d_wednesday.parquet")
    tr.cycle=pd.to_datetime(tr.cycle)
    ref=pd.read_csv("training/manifests/glo12_paired.csv",parse_dates=["cycle"]).sort_values("cycle")
    n=len(ref); a,b=int(n*.7),int(n*.85)
    splits=dict(zip(ref.cycle,["train" if i<a else "val" if a<i<b else "test" if i>b else "buffer" for i in range(n)]))
    # Confirm actual cached split assignments, including other 2024 systems.
    for cache in ("cache_annual_cpu","cache_glonet_annual","cache_glow_annual"):
        idx=pd.read_csv(Path("training")/cache/"index.csv",parse_dates=["cycle"])
        for c,s in idx[["cycle","split"]].drop_duplicates().itertuples(index=False,name=None):
            if c in splits and splits[c]!=s: raise ValueError(f"Split mismatch {c}: {s}")
    cfg=dict(common_grid=True,patch_size=64,input_days=6)
    OUT.mkdir(exist_ok=False)
    rows=[]; rejects=[]
    for cycle,g in tr.groupby("cycle"):
        split=splits.get(cycle,"buffer")
        if split=="buffer": continue
        start=cycle+pd.Timedelta(hours=12)
        fields=[]
        for t in pd.date_range(start,periods=7,freq="D"):
            files=list((ROOT/str(t.year)).rglob(f"dataset-uv-rep-daily_{t:%Y%m%d}T1200Z_P*.nc"))
            if len(files)!=1: raise ValueError(f"Expected one file for {t}: {files}")
            with xr.open_dataset(files[0]) as ds:
                if ds.sizes["time"]!=1 or pd.Timestamp(ds.time.values[0])!=t: raise ValueError(f"Time mismatch {files[0]}")
                if any(ds[k].attrs.get("units")!="m/s" for k in ("uo","vo")): raise ValueError("Unexpected units")
                fields.append(ds[["uo","vo"]].sel(depth=15,longitude=slice(-84,-6),latitude=slice(16,64)).load())
        ds=xr.concat(fields,dim="time",join="exact")
        for pid,p in g.groupby("particle_id"):
            try:
                p=p.sort_values("lead_hours")
                if not np.array_equal(p.lead_hours.values,np.arange(25)*6): raise ValueError("Incomplete trajectory")
                lon,lat=p.lon.to_numpy(),p.lat.to_numpy()
                x,y=lon[0],lat[0]
                if not (-80<=x<=-10 and 20<=y<=60): raise ValueError("Outside region")
                uv,mask,grid,initial=patch(ds,start,x,y,cfg)
                target=np.stack([((lon[1:]-x+180)%360-180)*111.195*np.cos(np.deg2rad(y)),(lat[1:]-y)*111.195],axis=-1).astype("float32")
                if not np.isfinite(target).all(): raise ValueError("Nonfinite target")
                if ((target<grid.reshape(2,-1).min(1))|(target>grid.reshape(2,-1).max(1))).any(): raise ValueError("Trajectory exits patch")
                path=OUT/f"{len(rows):08d}.npz"
                np.savez_compressed(path,uv=uv,mask=mask,grid=grid,initial=initial,target=target)
                rows.append(dict(path=str(path),split=split,cycle=cycle,particle_id=f"{cycle:%Y%m%d}:{pid}"))
            except ValueError as exc:
                rejects.append(dict(cycle=cycle,particle_id=pid,reason=str(exc)))
        print(cycle,split,len(rows),flush=True)
    pd.DataFrame(rejects).to_csv(OUT/"rejected.csv",index=False)
    idx=pd.DataFrame(rows)
    if set(idx.split)!={"train","val","test"}: raise ValueError("Empty split")
    idx.to_csv(OUT/"index.csv",index=False)
    print(idx.split.value_counts())
if __name__=="__main__": main()
