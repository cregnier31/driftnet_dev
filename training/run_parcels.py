"""Ocean Parcels RK4 on raw cached daily UV, local flat coordinates in metres.

Requires parcels 3.x and zarr. Linear temporal interpolation, last daily
field held constant to the forecast endpoint. Dry cells have cached zero UV;
tracks touching a dry interpolation stencil or exiting the patch are rejected.
This is a cache-matched baseline, not native-grid spherical advection.
"""
import argparse
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

def integrate(path,days,dt):
    from parcels import FieldSet, ParticleSet, ScipyParticle, AdvectionRK4
    import xarray as xr
    with np.load(path) as f:
        uv=f["uv"][:days]
        grid=f["grid"]
        mask=f["mask"].astype(bool)
    x=grid[0,0,:].astype(float)*1000
    y=grid[1,:,0].astype(float)*1000
    if len(uv)!=days or not np.allclose(grid[0]*1000,x[None,:],atol=.1) or not np.allclose(grid[1]*1000,y[:,None],atol=.1):
        raise ValueError("Not a regular local rectilinear grid")
    if not (np.diff(x)>0).all() or not (np.diff(y)>0).all():
        raise ValueError("Nonascending grid")
    uv=np.concatenate([uv,uv[-1:]],axis=0)
    field=FieldSet.from_data({"U":uv[:,0],"V":uv[:,1]},
        {"lon":x,"lat":y,"time":np.arange(days+1)*86400.},
        mesh="flat",allow_time_extrapolation=False)
    particles=ParticleSet.from_list(fieldset=field,pclass=ScipyParticle,lon=[0.],lat=[0.],time=[0.],lonlatdepth_dtype=np.float64)
    # Check every RK4 stage's interpolation stencil, not just output positions.
    def wet(px,py):
        i=np.searchsorted(x,px,side="right")-1
        j=np.searchsorted(y,py,side="right")-1
        return 0<=i<len(x)-1 and 0<=j<len(y)-1 and mask[j:j+2,i:i+2].all()
    # Parcels performs RK4; audit intermediate positions with a matching
    # trilinear interpolator on the same field.
    from scipy.interpolate import RegularGridInterpolator
    axes=(np.arange(days+1)*86400.,y,x)
    interp=[RegularGridInterpolator(axes,uv[:,k],bounds_error=True) for k in range(2)]
    def velocity(t,p):
        if not wet(*p):
            raise ValueError("Dry stencil or patch exit")
        return np.array([float(v([[t,p[1],p[0]]])[0]) for v in interp])
    # Audit the entire path independently before running Parcels.
    pos=np.zeros(2)
    for t in range(0,days*86400,dt):
        k1=velocity(t,pos)
        k2=velocity(t+dt/2,pos+dt*k1/2)
        k3=velocity(t+dt/2,pos+dt*k2/2)
        k4=velocity(t+dt,pos+dt*k3)
        pos+=dt*(k1+2*k2+2*k3+k4)/6
        if not wet(*pos):
            raise ValueError("Dry stencil or patch exit")
    with tempfile.TemporaryDirectory() as tmp:
        store=str(Path(tmp)/"track.zarr")
        output=particles.ParticleFile(name=store,outputdt=21600)
        particles.execute(AdvectionRK4,runtime=days*86400,dt=dt,output_file=output)
        with xr.open_zarr(store) as ds:
            xx=np.asarray(ds.lon.values).ravel()
            yy=np.asarray(ds.lat.values).ravel()
            tt=np.asarray(ds.time.values).ravel()
        if np.issubdtype(tt.dtype,np.timedelta64):
            tt=tt/np.timedelta64(1,"s")
        elif np.issubdtype(tt.dtype,np.datetime64):
            tt=(tt-tt[0])/np.timedelta64(1,"s")
        valid=np.isfinite(xx)&np.isfinite(yy)&np.isfinite(tt)
        xx,yy,tt=xx[valid],yy[valid],tt[valid]
        # Parcels versions may omit the terminal output; use final particle state.
        if len(tt)==4*days and np.allclose(tt,np.arange(4*days)*21600):
            xx=np.append(xx,float(particles.lon[0]))
            yy=np.append(yy,float(particles.lat[0]))
            tt=np.append(tt,days*86400)
        if len(tt)!=4*days+1 or not np.allclose(tt,np.arange(4*days+1)*21600):
            raise ValueError("Unexpected Parcels output timestamps")
        if not np.allclose([xx[-1],yy[-1]],pos,atol=10,rtol=0):
            raise ValueError("Parcels and independent RK4 audit disagree")
        return np.column_stack([xx,yy])/1000

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--dt",type=int,default=900)
    p.add_argument("--limit",type=int,help="Pilot cases per system")
    a=p.parse_args()
    import parcels
    print("Parcels version",parcels.__version__,flush=True)
    if a.dt<=0 or 21600%a.dt: p.error("dt must divide six hours")
    data=pd.read_csv(a.predictions)
    out=Path(a.output)
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; failures=[]
    for system,g in data.groupby("system"):
        paths=list(g.groupby("path"))
        for path,h in paths[:a.limit]:
            try:
                steps=sorted(h.step.tolist())
                days=(len(steps)-1)//4
                if steps!=list(range(4*days+1)): raise ValueError("Incomplete steps")
                xy=integrate(path,days,a.dt)
                rows.extend((system,path,i,*v) for i,v in enumerate(xy))
            except Exception as e:
                failures.append((system,path,type(e).__name__,str(e)))
        print(system,"attempted",len(paths[:a.limit]),flush=True)
        pd.DataFrame(rows,columns=["system","path","step","x_km","y_km"]).to_csv(out/"tracks.csv",index=False)
        pd.DataFrame(failures,columns=["system","path","error","detail"]).to_csv(out/"failures.csv",index=False)
    if not rows: raise RuntimeError("No successful tracks; inspect failures.csv")

if __name__=="__main__":
    main()
