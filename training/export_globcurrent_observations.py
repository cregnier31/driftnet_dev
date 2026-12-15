"""Export daily diagnostic coordinates without inferring timestamps or SVP IDs."""
import argparse
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diagnostics", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--days", type=int, default=6)
    a = p.parse_args()
    if not 1 <= a.days <= 28:
        p.error("--days must be in 1..28")
    with a.diagnostics.open("rb") as f:
        entries = pickle.load(f)
    keys = ("observed_lon", "observed_lat", "model_lon", "model_lat",
            "instantaneous_separation_km", "normalized_error", "skill",
            "observed_path_km", "model_path_km", "valid_pair")
    frames = []
    for i, entry in enumerate(entries):
        d = entry["liu_diagnostics_daily"]
        lon = np.asarray(d["initial_observed_lon"], dtype=float)
        lat = np.asarray(d["initial_observed_lat"], dtype=float)
        n = len(lon)
        if lon.shape != (n,) or lat.shape != (n,):
            raise ValueError(f"Entry {i}: invalid initial coordinates")
        cols = dict(entry=i, particle_row=np.repeat(np.arange(n), a.days),
                    daily_bin=np.tile(np.arange(1, a.days+1), n),
                    initial_observed_lon=np.repeat(lon, a.days),
                    initial_observed_lat=np.repeat(lat, a.days))
        for key in keys:
            x = np.asarray(d[key])
            if x.shape != (n, 28):
                raise ValueError(f"Entry {i}: {key} has shape {x.shape}")
            cols[key] = x[:, :a.days].reshape(-1)
        frame = pd.DataFrame(cols)
        valid = frame.valid_pair.eq(1)
        for key in ("observed_lon", "observed_lat", "model_lon", "model_lat"):
            valid &= np.isfinite(frame[key])
        valid &= frame.observed_lat.between(-90, 90)
        valid &= frame.model_lat.between(-90, 90)
        frame["coordinate_pair_valid"] = valid
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        raise FileExistsError(a.output)
    result.to_parquet(a.output, index=False)
    print("Entries:", len(entries))
    print("Particle rows:", result[["entry", "particle_row"]].drop_duplicates().shape[0])
    print("Daily rows:", len(result))
    print(result.groupby("daily_bin").coordinate_pair_valid.agg(["sum", "count", "mean"]))
    print("Saved:", a.output)
    print("Daily bins only; absolute timestamps and true drifter IDs not established.")

if __name__ == "__main__":
    main()
