"""Plot E38 saved examples and lead-time diagnostics; no model required."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True,help="E38 output directory")
    args = parser.parse_args()
    root = args.run
    table = pd.read_csv(root/"leadtime.csv")
    fig,axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for system,g in table.groupby("system"):
        d = g.lead_hours/24
        axes[0,0].plot(d,g.rmse_km,label=system)
        axes[0,1].plot(d,g.rms_spread_km,label=system)
        axes[1,0].plot(d,g.coverage_50,label=system)
        axes[1,1].plot(d,g.coverage_90,label=system)
    for ax,title,ylabel in zip(axes.flat,["Mean-position error","Predicted spread","50% region coverage","90% region coverage"],["RMSE (km)","RMS spread (km)","Fraction","Fraction"]):
        ax.set(title=title,xlabel="Lead time (days)",ylabel=ylabel)
        ax.grid(alpha=.2)
    for ax,level in zip(axes[1],[.5,.9]):
        ax.axhline(level,color="black",linestyle="--",label="Nominal")
        ax.set_ylim(0,1.02)
    axes[0,0].legend()
    fig.savefig(root/"leadtime.png",dpi=150)
    plt.close(fig)
    for file in sorted(root.glob("example_*.npz")):
        with np.load(file) as data:
            pdf,grid,mask,mean,target = (data[key] for key in ("pdf","grid","mask","mean","target"))
        ts = list(range(3,len(pdf),4))
        fig,axes = plt.subplots(2,(len(ts)+1)//2,figsize=(14,8),layout="constrained",squeeze=False)
        maxmass = max(float(pdf[t].max()) for t in ts)
        for ax,t in zip(axes.flat,ts):
            mesh = ax.pcolormesh(grid[0],grid[1],np.ma.masked_where(~mask.astype(bool),pdf[t]),shading="nearest",cmap="viridis",vmin=0,vmax=maxmass)
            ax.plot(mean[:t+1,0],mean[:t+1,1],color="white",lw=1,label="Mean")
            ax.plot(target[:t+1,0],target[:t+1,1],color="orange",lw=1,label="Reference")
            ax.scatter(*mean[t],c="white",s=18,edgecolors="black")
            ax.scatter(*target[t],c="orange",s=18,edgecolors="black")
            ax.set(title=f"Day {(t+1)/4:g}",xlabel="East (km)",ylabel="North (km)",aspect="equal")
        for ax in list(axes.flat)[len(ts):]:
            ax.set_visible(False)
        axes.flat[0].legend(loc="upper left")
        fig.colorbar(mesh,ax=list(axes.flat),label="Cell probability mass",shrink=.8)
        fig.savefig(file.with_suffix(".png"),dpi=150)
        plt.close(fig)


if __name__=="__main__":
    main()
