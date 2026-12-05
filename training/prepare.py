"""Prepare cached samples from a verified cycle manifest and long-form trajectories."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from source import open_forecast, patch, discover

def prepare(cfg):
    s,d=cfg["source"],cfg["data"]
    cycles=pd.read_csv(d["manifest"],parse_dates=["cycle"])
    if cycles.cycle.duplicated().any():
        raise ValueError("Duplicate forecast cycles")
    cycles=cycles.sort_values("cycle").reset_index(drop=True)
    n=len(cycles)
    a,b=int(n*.7),int(n*.85)
    if a<1 or b-a<2 or n-b<2:
        raise ValueError("Need more cycles for buffered splits")
    cycles["split"]=["train" if i<a else "val" if a<i<b else "test" if i>b else "buffer" for i in range(n)]
    if d.get("reference_manifest"):
        ref=pd.read_csv(d["reference_manifest"],parse_dates=["cycle"]).sort_values("cycle").reset_index(drop=True)
        a,b=int(len(ref)*.7),int(len(ref)*.85)
        # Preserve GLO12 partitions; require identical cycle dates for regular systems.
        mapping=dict(zip(ref.cycle,["train" if i<a else "val" if a<i<b else "test" if i>b else "buffer" for i in range(len(ref))]))
        cycles["split"]=cycles.cycle.map(mapping).fillna("buffer")
    tr=pd.read_parquet(d["trajectories"])
    for col in ("cycle","time"):
        tr[col]=pd.to_datetime(tr[col])
    tr=tr[tr.scheme==d["scheme"]].merge(cycles,on="cycle",validate="many_to_one")
    tr=tr[tr.split!="buffer"]
    if d.get("pilot_cycles_per_split"):
        keep=cycles[cycles.split!="buffer"].groupby("split").head(d["pilot_cycles_per_split"]).cycle
        tr=tr[tr.cycle.isin(keep)]
    # Remove drifter IDs spanning splits (IDs must be stable across cycles).
    shared=tr.groupby("particle_id").split.nunique()
    tr=tr[~tr.particle_id.isin(shared[shared>1].index)]
    out=Path(d["cache"])
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    rejects=[]
    for cycle,group in tr.groupby("cycle"):
        print(f"Preparing {cycle.date()} ({group.split.iloc[0]}), {group.particle_id.nunique()} candidates", flush=True)
        with open_forecast(group.store.iloc[0],s) as ds:
            if d.get("preload_region", False):
                west,east,south,north=d["region"]
                margin=s["patch_size"] / 2 * max(float(np.max(np.diff(ds.longitude.values))),float(np.max(np.diff(ds.latitude.values)))) + 0.2
                ds=ds.sel(longitude=slice(west-margin,east+margin),latitude=slice(south-margin,north+margin)).load()

            accepted=0
            for pid,g in group.groupby("particle_id"):
                if d.get("max_particles_per_cycle") and accepted>=d["max_particles_per_cycle"]:
                    break
                try:
                    g=g.sort_values("time")
                    start=g.time.iloc[0]
                    if start<cycle or start>=cycle+pd.Timedelta(days=1):
                        raise ValueError("Not a cycle-start trajectory")
                    times=pd.date_range(start,periods=s["steps"]+1,freq=f'{s["step_hours"]}h')
                    if g.time.duplicated().any():
                        raise ValueError("Duplicate trajectory timestamps")
                    g=g.set_index("time").reindex(times)
                    lon,lat=g.lon.to_numpy(),g.lat.to_numpy()
                    if not np.isfinite([lon,lat]).all():
                        raise ValueError("Incomplete trajectory")
                    if start != pd.Timestamp(ds.time.values[0]):
                        raise ValueError("Release does not match first forecast timestamp")
                    if times[-1]>pd.Timestamp(ds.time.values[-1])+pd.Timedelta(hours=s.get("target_extension_hours",0)):
                        raise ValueError("Target outside forecast")
                    x0,y0=lon[0],lat[0]
                    x0=(x0+180)%360-180
                    west,east,south,north=d["region"]
                    if not (west<=x0<=east and south<=y0<=north):
                        raise ValueError("Outside pilot region")
                    uv,mask,grid,initial=patch(ds,start,x0,y0,s)
                    target=np.stack([((lon[1:]-x0+180)%360-180)*111.195*np.cos(np.deg2rad(y0)),(lat[1:]-y0)*111.195],axis=-1).astype("float32")
                    if ((target<grid.reshape(2,-1).min(1))|(target>grid.reshape(2,-1).max(1))).any():
                        raise ValueError("Trajectory exits patch")
                    path=out/f"{len(rows):08d}.npz"
                    np.savez_compressed(path,uv=uv,mask=mask,grid=grid,initial=initial,target=target)
                    rows.append(dict(path=str(path),split=g.split.dropna().iloc[0],cycle=cycle,particle_id=pid))
                    accepted+=1
                except ValueError as exc:
                    rejects.append(dict(cycle=cycle,particle_id=pid,reason=str(exc)))
        print(f"Finished {cycle.date()}: {accepted} accepted; {len(rows)} total", flush=True)
    pd.DataFrame(rejects,columns=["cycle","particle_id","reason"]).to_csv(out/"rejected.csv",index=False)
    index=pd.DataFrame(rows,columns=["path","split","cycle","particle_id"])
    index.to_csv(out/"index.csv",index=False)
    print(index.split.value_counts())
    if set(index.split)!={"train","val","test"}:
        raise RuntimeError("Empty split; inspect rejected.csv")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="training/config.yaml")
    p.add_argument("--discover",action="store_true")
    args=p.parse_args()
    with open(args.config) as f: cfg=yaml.safe_load(f)
    if args.discover:
        for path in discover(cfg["source"]): print(path)
    else: prepare(cfg)
