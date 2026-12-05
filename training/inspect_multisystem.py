"""Pair regular-grid forecasts and inspect metadata without loading velocity arrays."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import s3fs
import xarray as xr

SOURCES = {
    "GLO12": "oceanbench-bucket/public/GLO12",
    "GLO12_025": "oceanbench-bucket/public/GLO12",
    "GLONET": "oceanbench-bucket/public/ml-forecast-outputs/glonet",
    "GLOW": "oceanbench-bucket/dev/ml-forecast-outputs/glowcascade_v5_ring",
}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="training/manifests/multisystem_trajectories.csv")
    p.add_argument("--output", default="training/manifests")
    args = p.parse_args()
    df = pd.read_csv(args.manifest, parse_dates=["cycle"])
    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": "https://s3.waw3-1.cloudferro.com"})
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    for system, prefix in SOURCES.items():
        rows = df[df.system == system].copy()
        entries = set(x.rstrip("/") for x in fs.ls(prefix, detail=False))
        paths = rows.cycle.dt.strftime("%Y%m%d").map(lambda d: prefix + "/" + d + ".zarr")
        found = paths.isin(entries)
        missing.extend(dict(system=system, cycle=str(c.date()), store=s) for c,s in zip(rows.loc[~found,"cycle"], paths[~found]))
        rows = rows.loc[found].copy()
        rows["store"] = "s3://" + paths[found]
        print("\nSYSTEM:", system, "MATCHED:", len(rows), "MISSING:", int((~found).sum()), flush=True)
        if rows.empty:
            continue
        rows.to_csv(out / f"{system.lower()}_paired.csv", index=False)
        path = rows.store.iloc[0].removeprefix("s3://")
        with xr.open_zarr(fs.get_mapper(path), consolidated=None, chunks=None) as ds:
            print("STORE:", path)
            print("SIZES:", dict(ds.sizes))
            print("VARIABLES:", list(ds.data_vars))
            for name in ("time", "depth", "longitude", "latitude", "lon", "lat"):
                if name not in ds.coords:
                    continue
                a = ds[name].values
                if name in ("time", "depth"):
                    print(name, a)
                    if name == "depth" and a.ndim == 1:
                        print("Nearest depth to 15 m:", a[np.argmin(abs(a-15))])
                elif a.ndim == 1 and len(a)>1:
                    print(name, "range:", a.min(), a.max(), "median spacing:", np.median(np.diff(a)))
            for name in ("uo", "vo"):
                if name in ds:
                    v = ds[name]
                    print(name, "dims:", v.dims, "units:", v.attrs.get("units"), "chunks:", v.encoding.get("chunks"))
        if system == "GLO12_025":
            print("NOTE: paired native source only; conservative remapping still required.")
    pd.DataFrame(missing, columns=["system","cycle","store"]).to_csv(out / "missing_regular_forecasts.csv", index=False)
    print("\nTotal missing regular forecasts:", len(missing))
    print("GLOENS intentionally excluded: separate U/V discovery required.")

if __name__ == "__main__":
    main()
