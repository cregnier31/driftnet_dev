"""Aggregate trusted GlobCurrent diagnostic pickles; daily bins, not endpoint FDE."""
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
        p.error("--days must be between 1 and 28")
    with a.diagnostics.open("rb") as f:
        entries = pickle.load(f)
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected nonempty list of diagnostic entries")
    rows = []
    shapes = []
    for i, e in enumerate(entries):
        arrays = {}
        for key in ("sep_dist_daily", "persistence_sep_daily",
                    "liu_skill_daily", "persistence_liu_skill_daily"):
            x = np.asarray(e[key], dtype=float)
            if x.ndim < 2 or x.shape[-1] != 28:
                raise ValueError(f"Entry {i}: unexpected {key} shape {x.shape}")
            arrays[key] = x.reshape(-1, 28)
        if len({x.shape for x in arrays.values()}) != 1:
            raise ValueError(f"Entry {i}: particle dimensions differ")
        for key, value in e.get("liu_diagnostics_daily", {}).items():
            shapes.append(dict(entry=i, key=key, shape=str(np.shape(value))))
        for metric, model, base in (
            ("daily_separation", "sep_dist_daily", "persistence_sep_daily"),
            ("daily_liu_skill", "liu_skill_daily", "persistence_liu_skill_daily"),
        ):
            for day in range(a.days):
                x, y = arrays[model][:, day], arrays[base][:, day]
                valid = np.isfinite(x) & np.isfinite(y)
                x, y = x[valid], y[valid]
                rows.append(dict(entry=i, day=day+1, metric=metric,
                                 n_total=len(valid), n_pairs=len(x),
                                 model_sum=x.sum(), persistence_sum=y.sum(),
                                 wins=int((x < y if metric == "daily_separation" else x > y).sum())))
    cycles = pd.DataFrame(rows)
    totals = cycles.groupby(["metric", "day"], as_index=False)[
        ["n_total", "n_pairs", "model_sum", "persistence_sum", "wins"]].sum()
    for table in (cycles, totals):
        n = table.n_pairs.replace(0, np.nan)
        table["globcurrent_mean"] = table.model_sum / n
        table["persistence_mean"] = table.persistence_sum / n
        table["coverage"] = table.n_pairs / table.n_total
        table["win_fraction"] = table.wins / n
        table["difference"] = table.globcurrent_mean - table.persistence_mean
    a.output.mkdir(parents=True, exist_ok=False)
    cycles.to_csv(a.output / "globcurrent_cycle_metrics.csv", index=False)
    totals.to_csv(a.output / "globcurrent_daily_metrics.csv", index=False)
    totals[totals.day == a.days].to_csv(a.output / "globcurrent_summary.csv", index=False)
    pd.DataFrame(shapes).to_csv(a.output / "diagnostic_shapes.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for metric, group in totals.groupby("metric"):
        fig, ax = plt.subplots()
        ax.plot(group.day, group.globcurrent_mean, "o-", label="GlobCurrent")
        ax.plot(group.day, group.persistence_mean, "o-", label="Persistence")
        ax.set(xlabel="Daily bin (1-based)", ylabel=metric.replace("_", " "))
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.output / f"globcurrent_{metric}.png", dpi=160)
        plt.close(fig)
    print(f"Entries: {len(entries)}")
    print(totals.to_string(index=False))
    print("Daily diagnostic bins only; particle rows assumed aligned within each entry.")
    print("No endpoint FDE or absolute release dates inferred.")

if __name__ == "__main__":
    main()
