"""Prepare six-day retrospective ADT sidecars without changing UV caches."""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
import xarray as xr
import yaml

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="Original preparation YAML for this system")
    p.add_argument("--aviso", default="/scratch/cregnier/ALTIMETRY")
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, help="Pilot samples per split")
    a = p.parse_args()
    d = yaml.safe_load(Path(a.config).read_text())["data"]
    idx = pd.read_csv(Path(d["cache"])/"index.csv", parse_dates=["cycle"])
    if a.limit is not None:
        if a.limit < 1: raise ValueError("Positive limit required")
        idx = idx.groupby("split", group_keys=False).head(a.limit)
    tr = pd.read_parquet(d["trajectories"])
    tr = tr[tr.scheme == d["scheme"]].copy()
    for c in ("cycle", "time"): tr[c] = pd.to_datetime(tr[c])
    starts = tr.sort_values("time").drop_duplicates(["cycle","particle_id"])
    idx = idx.merge(starts[["cycle","particle_id","time","lon","lat"]], on=["cycle","particle_id"], how="left", validate="one_to_one")
    if idx[["time","lon","lat"]].isna().any().any(): raise ValueError("Missing release coordinates")
    files = {}
    for f in Path(a.aviso).glob("dt_global_allsat_phy_l4_*.nc"):
        m = re.fullmatch(r"dt_global_allsat_phy_l4_(\d{8})_(\d{8})\.nc", f.name)
        if not m: continue
        day = pd.to_datetime(m[1], format="%Y%m%d")
        if day in files: raise ValueError(f"Duplicate ADT date {day}")
        files[day] = f
    needed = {t.normalize()+pd.Timedelta(days=k) for t in idx.time for k in range(6)}
    missing = needed-files.keys()
    if missing: raise ValueError(f"Missing {len(missing)} ADT dates: {sorted(missing)[:10]}")
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    total = squares = count = 0.
    for day, group in idx.groupby(idx.time.dt.normalize()):
        fields = []
        for k in range(6):
            date = day + pd.Timedelta(days=k)
            with xr.open_dataset(files[date]) as ds:
                if ds.sizes["time"] != 1 or pd.Timestamp(ds.time.values[0]).normalize()!=date:
                    raise ValueError(f"Unexpected time in {files[date]}")
                if ds.adt.attrs.get("units") != "m": raise ValueError("ADT units must be m")
                fields.append(ds.adt.isel(time=0, drop=True).load())
        for r in group.itertuples():
            with np.load(r.path) as f:
                grid, wet = f["grid"], f["mask"].astype(bool)
            lon = (r.lon + 180)%360-180
            x = lon + grid[0,0,:]/(111.195*np.cos(np.deg2rad(r.lat)))
            y = r.lat + grid[1,:,0]/111.195
            if x.min() < -179.9375 or x.max() > 179.9375:
                raise ValueError("Longitude boundary not supported")
            z = np.stack([v.interp(longitude=x,latitude=y).transpose("latitude","longitude").values for v in fields]).astype("float32")
            valid = np.isfinite(z) & wet[None]
            path = out / f"{len(rows):08d}.npz"
            np.savez_compressed(path, adt=np.where(valid,z,0)[:,None], adt_valid=valid[:,None])
            if r.split == "train":
                vals = z[valid].astype("float64")
                total += vals.sum(); squares += (vals**2).sum(); count += vals.size
            rows.append(dict(path=r.path, satellite_path=str(path), split=r.split, cycle=r.cycle, particle_id=r.particle_id, valid_fraction=valid.sum()/(6*wet.sum())))
        print(f"{day.date()}: {len(rows)}/{len(idx)} samples",flush=True)
    if count == 0: raise ValueError("No valid training ADT")
    mean = total/count
    np.savez(out/"normalization.npz", mean=mean, std=np.sqrt(max(squares/count-mean**2,1e-8)), count=count, sum=total, sum_squares=squares)
    pd.DataFrame(rows).to_csv(out/"index.csv",index=False)
    print(pd.DataFrame(rows).groupby("split").valid_fraction.agg(["count","mean","min"]))
    print("Retrospective ADT only; not operational forecast inputs.")

if __name__ == "__main__":
    main()
