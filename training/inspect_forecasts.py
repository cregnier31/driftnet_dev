"""Inspect GLO12 stores and optionally build a cycle manifest."""
import argparse
from pathlib import Path
import re
import pandas as pd
import yaml
from source import discover, open_forecast

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="training/config.yaml")
    p.add_argument("--store", help="Inspect a single store without discovery")
    p.add_argument("--manifest", action="store_true")
    p.add_argument("--cycle-regex", help="Regex with named group cycle matching initialization date in store path")
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    stores = [args.store] if args.store else discover(cfg["source"])
    if not stores:
        p.error("No stores found")
    print("Stores:", len(stores))
    print("\n".join(stores[:5]))
    with open_forecast(stores[0], cfg["source"]) as ds:
        print(ds)
        print("Times:", ds.time.values)
        print("Depth:", ds.coords.get("depth"))
        for name in ("uo", "vo"):
            print(name, ds[name].attrs)
    if not args.manifest:
        return
    if not args.cycle_regex or args.store:
        p.error("Manifest requires full discovery and an explicit --cycle-regex")
    pattern = re.compile(args.cycle_regex)
    if "cycle" not in pattern.groupindex:
        p.error("Regex must contain named group cycle")
    rows = []
    for store in stores:
        matches = list(pattern.finditer(store))
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one cycle match: {store}")
        cycle = pd.Timestamp(matches[0].group("cycle"))
        if pd.isna(cycle) or cycle != cycle.normalize():
            raise ValueError(f"Invalid daily cycle: {store}")
        rows.append({"cycle": cycle.strftime("%Y-%m-%d"), "store": store})
    frame = pd.DataFrame(rows).sort_values("cycle")
    if frame.cycle.duplicated().any():
        raise ValueError("Multiple stores per cycle; inspect archive layout")
    out = Path(cfg["data"]["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as f:
        frame.to_csv(f, index=False)
    print(f"Wrote {len(frame)} cycles to {out}")

if __name__ == "__main__":
    main()
