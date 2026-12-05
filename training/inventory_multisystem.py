"""Inventory compatible numerical trajectories without modifying source files."""
import argparse
from pathlib import Path
import re
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/scratch/cregnier/WORK_lagrangian/AdvectionRK4")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--output", default="training/manifests")
    args = parser.parse_args()
    durations = {"GLO12": 10, "GLO12_025": 10, "GLONET": 10, "GLOW": 9, "GLOENS": 26}
    rows = []
    for system, days in durations.items():
        folder = Path(args.root) / f"DRIFT_{system}"
        for p in sorted(folder.rglob("Trajectories_*.parquet")):
            if f"_drift{days}_" not in str(p):
                continue
            dt = re.search(r"_dt(\d+)_", str(p))
            dates = re.findall(r"\d{8}", p.name)
            if not dt or len(dates) < 2:
                continue
            dt = int(dt.group(1))
            cycle = pd.to_datetime(dates[0], format="%Y%m%d")
            if cycle.year != args.year:
                continue
            if dt != 15 and not (system == "GLOW" and dt == 5):
                continue
            rows.append(dict(system=system, cycle=cycle, duration_days=days,
                             dt_minutes=dt, trajectory=str(p), scheme="AdvectionRK4"))
    if not rows:
        raise RuntimeError("No matching trajectory files found")
    df = pd.DataFrame(rows).sort_values(["system", "cycle"])
    duplicates = df[df.duplicated(["system", "cycle"], keep=False)]
    if not duplicates.empty:
        print("Duplicate cycles requiring verification:")
        print(duplicates.to_string(index=False))
        raise SystemExit(1)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "multisystem_trajectories.csv", index=False)
    for system, group in df.groupby("system"):
        group.to_csv(out / f"{system.lower()}_trajectories.csv", index=False)
    print(df.groupby("system").agg(cycles=("cycle", "nunique"),
                                  first_cycle=("cycle", "min"),
                                  last_cycle=("cycle", "max")))
    print("\nTotal system-cycle pairs:", len(df))

if __name__ == "__main__":
    main()
