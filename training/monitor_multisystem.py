"""Read-only terminal monitor for CPU and GPU DriftNet runs."""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotext as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="training/runs/e11_gpu_49205")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--refresh", type=float, default=10)
    args = parser.parse_args()
    if args.refresh <= 0 or (args.epochs is not None and args.epochs <= 0):
        parser.error("epochs and refresh must be positive")
    run = Path(args.run)
    path = run / "history.csv"
    config_path = run / "args.json"

    while True:
        try:
            config = json.loads(config_path.read_text()) if config_path.exists() else {}
            total = args.epochs or config.get("epochs")
            df = pd.read_csv(path).dropna(subset=["epoch", "val_mse_km2"])
            df = df.sort_values("epoch").drop_duplicates("epoch", keep="last")
            if df.empty:
                raise pd.errors.EmptyDataError("No complete epochs")
            df["val_rmse"] = np.sqrt(df.val_mse_km2)
            epoch = int(df.epoch.iloc[-1])
            best = df.loc[df.val_mse_km2.idxmin()]
            initial = df.val_rmse.iloc[0]
            current = df.val_rmse.iloc[-1]
            method = config.get("method", "multisystem")
            device = config.get("device", "unspecified")
            width = config.get("width")
            selection = config.get("selection", "mse")
            terminal = shutil.get_terminal_size((100, 40))
            plt.clear_figure()
            plt.theme("dark")
            plt.plotsize(min(terminal.columns, 120), max(12, min(terminal.lines - 15, 25)))
            if "train_mse_km2" in df:
                plt.plot(df.epoch.tolist(), np.sqrt(df.train_mse_km2).tolist(),
                         label="Training", color="cyan", marker="dot")
            plt.plot(df.epoch.tolist(), df.val_rmse.tolist(),
                     label="Validation", color="orange", marker="dot")
            plt.scatter([int(best.epoch)], [float(best.val_rmse)],
                        label="Best RMSE", color="green", marker="dot")
            plt.title(f"DriftNet - {method}" + (f" F{width}" if width else "") + f" - {device.upper()}")
            plt.xlabel("Epoch")
            plt.ylabel("RMSE (km)")
            plt.xlim(1, max(total or epoch, 2))
            os.system("clear")
            plt.show()
            print(f"Run: {run.name} | Loss: {config.get('loss', 'unspecified')}")
            if total:
                progress = 100 * epoch / total
                filled = max(0, min(40, int(progress * .4)))
                print(f"Progress: {epoch}/{total} [{ '#' * filled}{'-' * (40-filled)}] {progress:.1f}%")
            else:
                print(f"Completed epochs: {epoch} (use --epochs to set total)")
            print(f"Initial validation RMSE: {initial:.3f} km")
            print(f"Current validation RMSE: {current:.3f} km")
            print(f"Best validation RMSE: {best.val_rmse:.3f} km (epoch {int(best.epoch)})")
            if initial > 0:
                print(f"Best RMSE improvement: {100*(initial-best.val_rmse)/initial:.2f}%")
            if "val_objective" in df and df.val_objective.notna().any():
                obj = df.loc[df.val_objective.idxmin()]
                print(f"Current objective: {df.val_objective.iloc[-1]:.6g}")
                print(f"Best objective: {obj.val_objective:.6g} (epoch {int(obj.epoch)})")
                if selection == "objective":
                    print(f"Selected checkpoint epoch: {int(obj.epoch)} (objective)")
            if selection == "mse":
                print(f"Selected checkpoint epoch: {int(best.epoch)} (MSE)")
            if config_path.exists():
                elapsed = path.stat().st_mtime - config_path.stat().st_mtime
                if elapsed > 0 and epoch > 0:
                    mean = elapsed / epoch
                    print(f"Approx. elapsed through last epoch: {elapsed/60:.1f} min")
                    print(f"Mean epoch duration: {mean:.1f} s")
                    if total:
                        print(f"Estimated remaining epochs: {max(0,total-epoch)*mean/3600:.2f} h (excludes final evaluation)")
            summary = run / "test_summary.csv"
            if total and epoch >= total:
                if summary.exists():
                    result = pd.read_csv(summary)
                    if len(result) and "system" in result:
                        print("\nFINAL TEST RESULTS\n" + result.to_string(index=False))
                        break
                print("All epochs logged; waiting for test summary.")
        except (FileNotFoundError, pd.errors.EmptyDataError, pd.errors.ParserError, json.JSONDecodeError):
            print("Waiting for complete training history...", end="\r", flush=True)
        time.sleep(args.refresh)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nMonitor stopped; training is unaffected.")
