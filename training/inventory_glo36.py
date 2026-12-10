"""Pair GLO36 trajectories using internal reference timestamps."""
from pathlib import Path
import pandas as pd
import s3fs
import xarray as xr

def main():
    root=Path("/scratch/cregnier/WORK_lagrangian/AdvectionRK4/DRIFT_GLO36")
    prefix="project-moi-glo36-oceanbench/public"
    fs=s3fs.S3FileSystem(anon=True,client_kwargs={"endpoint_url":"https://minio.dive.edito.eu"})
    stores={}
    for path in sorted(fs.ls(prefix)):
        if not path.endswith(".zarr"):
            continue
        with xr.open_zarr(fs.get_mapper(path),consolidated=None,chunks={}) as ds:
            first=pd.Timestamp(ds.first_day_datetime.values[0])
            if first.hour!=12 or first.minute or first.second:
                raise ValueError(f"Unexpected reference time: {path} {first}")
            cycle=first.normalize()
            if cycle in stores:
                raise ValueError(f"Duplicate reference: {cycle}")
            stores[cycle]="s3://"+path
    rows=[]
    for f in sorted(root.rglob("Trajectories_GLO36_*.parquet")):
        if "drift6_dt15_" not in str(f):
            continue
        cycle=pd.to_datetime(f.name.split("_")[2],format="%Y%m%d")
        if cycle not in stores:
            raise ValueError(f"No matching reference for {f}")
        rows.append(dict(cycle=cycle,store=stores[cycle],trajectory=str(f)))
    if not rows:
        raise ValueError("No GLO36 cycles found")
    df=pd.DataFrame(rows).sort_values("cycle")
    if df.cycle.duplicated().any():
        raise ValueError("Duplicate GLO36 cycles found")
    print(f"Found {len(df)} unique GLO36 cycles")
    out=Path("training/manifests/glo36_paired.csv")
    out.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(out,index=False,mode="x")
    print(df.to_string(index=False))
if __name__=="__main__":
    main()
