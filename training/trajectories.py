"""Convert paired weekly Parcels files to the training long-table schema."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def convert(manifest, output, release_hour, scheme, days=9):
    pairs = pd.read_csv(manifest, parse_dates=["cycle"])
    if pairs.cycle.duplicated().any():
        raise ValueError("Duplicate forecast cycles")
    frames = []
    inventory = []
    expected = np.arange(days * 4 + 1) * 21600
    for row in pairs.itertuples(index=False):
        df = pd.read_parquet(row.trajectory, columns=["t","x","y","particle_id"])
        count = 0
        for pid, g in df.groupby("particle_id"):
            # Retain exact six-hour samples from hourly or six-hour output.
            t = g.t.to_numpy(dtype=float)
            keep = np.isfinite(t) & (np.abs(t - np.rint(t / 21600) * 21600) <= 1)
            g = g.loc[keep & (t >= -1) & (t <= days * 86400 + 1)].sort_values("t")
            if len(g) != len(expected) or not np.allclose(g.t, expected, rtol=0, atol=1):
                continue
            if not np.isfinite(g[["x","y"]].to_numpy()).all():
                continue
            if not g.y.between(-90,90).all():
                continue
            frames.append(pd.DataFrame({
                "cycle": row.cycle,
                "particle_id": f"{row.cycle:%Y%m%d}:{pid}",
                "time": row.cycle + pd.Timedelta(hours=release_hour) + pd.to_timedelta(expected, unit="s"),
                "lon": g.x.to_numpy(),
                "lat": g.y.to_numpy(),
                "scheme": scheme,
            }))
            count += 1
        inventory.append({"cycle": row.cycle, "particles": df.particle_id.nunique(), f"complete_{days}d": count})
        print(row.cycle.date(), count)
    if not frames:
        raise ValueError("No complete trajectories")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    pd.concat(frames, ignore_index=True).to_parquet(output, index=False)
    pd.DataFrame(inventory).to_csv(output.with_suffix(".inventory.csv"), index=False)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="training/paired_cycles.csv")
    p.add_argument("--output", default="training/trajectories.parquet")
    p.add_argument("--release-hour", type=int, choices=range(24), required=True,
                   help="Verified UTC release hour; not inferred from relative time")
    p.add_argument("--scheme", required=True, help="Verified integration scheme")
    p.add_argument("--days", type=int, choices=range(1, 10), default=9)
    a = p.parse_args()
    convert(a.manifest, a.output, a.release_hour, a.scheme, a.days)
