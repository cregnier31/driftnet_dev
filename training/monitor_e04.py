"""Refresh an E04 training dashboard from the saved epoch history."""
import argparse
import json
import time
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

def draw(run):
    baseline = json.loads((run / "baseline_validation.json").read_text())
    path = run / "history.csv"
    h = pd.read_csv(path) if path.exists() else pd.DataFrame()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    a,b,c,d = axes.flat
    base = sum(v["rmse_6d_km"]**2 for v in baseline.values()) / len(baseline)
    a.axhline(base, linestyle="--", color="gray", label="E03 validation")
    if not h.empty:
        a.plot(h.epoch, h.train_mse_km2, label="Train (mixed horizons)")
        a.plot(h.epoch, h.val_mse_km2, label="Validation (6d)")
    a.set(title="Loss", xlabel="Epoch", ylabel="MSE (km²)")
    a.legend()
    for system, v in baseline.items():
        x = [0] + (h.epoch.tolist() if not h.empty else [])
        y = [v["rmse_6d_km"]] + (h[f"val_{system}_rmse_6d_km"].tolist() if not h.empty else [])
        b.plot(x,y,marker=".",label=system)
    b.set(title="Validation by system", xlabel="Epoch", ylabel="6-day RMSE (km)")
    b.legend()
    for system,v in baseline.items():
        if not h.empty:
            c.plot(h.epoch, 100*(1-h[f"val_{system}_rmse_6d_km"]/v["rmse_6d_km"]), label=system)
    c.axhline(0,color="gray",linestyle="--")
    c.set(title="Improvement vs E03",xlabel="Epoch",ylabel="RMSE reduction (%)")
    if not h.empty:
        c.legend()
    for name,style in [("baseline_test.json","--"),("metrics.json","-")]:
        p=run/name
        if p.exists():
            for system,v in json.loads(p.read_text()).items():
                y=v["mean_separation_km"]
                d.plot([(i+1)/4 for i in range(len(y))],y,style,label=f"{system} {'E03' if style=='--' else 'E04'}")
    d.set(title="Test separation (available after training)",xlabel="Forecast day",ylabel="Mean separation (km)")
    if d.lines:
        d.legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.2)
    fig.suptitle(f"E04 training | completed epochs: {len(h)}")
    fig.tight_layout()
    tmp=run/"monitor.tmp.png"
    fig.savefig(tmp,dpi=130)
    plt.close(fig)
    tmp.replace(run/"monitor.png")

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("training/runs/e04_cpu"))
    p.add_argument("--interval",type=float,default=60)
    p.add_argument("--once",action="store_true")
    args=p.parse_args()
    while True:
        try:
            draw(args.run)
            print(f"Updated {args.run / 'monitor.png'}",flush=True)
        except (OSError,ValueError,KeyError) as exc:
            print(f"Waiting for complete training metrics: {exc}",flush=True)
        if args.once:
            break
        time.sleep(max(1,args.interval))
