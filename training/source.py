"""GLO12 regular-grid forecast access; never combine forecast cycles."""
import warnings
import numpy as np
import pandas as pd
import xarray as xr

def discover(cfg):
    import s3fs
    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": cfg["endpoint"]})
    paths = fs.find(cfg["prefix"], withdirs=True)
    return sorted({"s3://" + p.split(".zarr")[0] + ".zarr"
                   for p in paths if ".zarr" in p})

def open_forecast(path, cfg):
    store = path
    if path.startswith("s3://"):
        import s3fs
        fs = s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": cfg["endpoint"]})
        path = fs.get_mapper(path)
    ds = xr.open_zarr(path, consolidated=None, chunks={})
    try:
        uv = ds[["uo", "vo"]]
        if cfg.get("glo36_time"):
            if uv.sizes.get("first_day_datetime") != 1:
                raise ValueError("Expected one forecast reference time")
            first = pd.Timestamp(uv.first_day_datetime.values[0])
            leads = uv.lead_day_index.values
            if not np.array_equal(leads, np.arange(7)):
                raise ValueError("Unexpected GLO36 lead days")
            times = first + pd.to_timedelta(leads, unit="D")
            uv = uv.isel(first_day_datetime=0, drop=True).rename({"lead_day_index":"time"}).assign_coords(time=times.values)
        uv = uv.rename({k:v for k,v in {"lat":"latitude","lon":"longitude"}.items() if k in uv.dims})
        if "depth" in uv.dims:
            depths = np.asarray(uv.depth.values)
            idx = int(np.argmin(abs(depths - cfg["depth_m"])))
            if cfg.get("depth_method") != "nearest" and abs(depths[idx] - cfg["depth_m"]) > cfg["depth_tolerance_m"]:
                raise ValueError("No matching depth")
            uv = uv.isel(depth=idx)
        else:
            raise ValueError("Depth absent: verify source depth before training")
        for name in ("latitude", "longitude", "time"):
            if uv[name].ndim != 1:
                raise ValueError("Expected regular grid and one-dimensional time")
        for name in ("uo", "vo"):
            if set(uv[name].dims) != {"time", "latitude", "longitude"}:
                raise ValueError("Unexpected velocity dimensions")
            raw = uv[name].attrs.get("units")
            if (raw is None or not str(raw).strip()) and cfg.get("allow_missing_velocity_units", False):
                warnings.warn(f"{store}: {name} missing units; assuming m/s by explicit configuration", RuntimeWarning)
                raw = "m s-1"
            unit = "".join(str(raw).lower().split()).replace("−", "-").replace("⁻¹", "-1")
            if unit not in ("m/s", "ms-1", "ms**-1", "ms^-1", "m.s-1", "m.s^-1", "meter/second", "meters/second", "metre/second", "metres/second"):
                raise ValueError(f"{store}: {name} units={raw!r}; expected m/s")
            uv[name].attrs["units"] = "m s-1"
        for dim in ("latitude", "longitude", "time"):
            if not uv.indexes[dim].is_monotonic_increasing:
                uv = uv.sortby(dim)
        uv.set_close(ds.close)
        return uv
    except Exception:
        ds.close()
        raise

def patch(ds, start, lon, lat, cfg):
    n = cfg["patch_size"]
    xs = np.asarray(ds.longitude.values)
    ys = np.asarray(ds.latitude.values)
    if cfg.get("common_grid"):
        spacing = 1/12
        xx = -180 + (round((lon+180)/spacing) + np.arange(n)-n//2)*spacing
        yy = -80 + (round((lat+80)/spacing) + np.arange(n)-n//2)*spacing
        if xx[0]<xs[0] or xx[-1]>xs[-1] or yy[0]<ys[0] or yy[-1]>ys[-1]:
            raise ValueError("Patch crosses grid boundary")
        times = pd.date_range(start, periods=cfg["input_days"], freq="D")
        if not times.isin(ds.time.values).all():
            raise ValueError("Missing daily input timestamps")
        i0=max(0,np.searchsorted(xs,xx[0])-1); i1=min(len(xs),np.searchsorted(xs,xx[-1])+1)
        j0=max(0,np.searchsorted(ys,yy[0])-1); j1=min(len(ys),np.searchsorted(ys,yy[-1])+1)
        sub=ds.isel(longitude=slice(i0,i1),latitude=slice(j0,j1)).sel(time=times)
        sub=sub.interp(longitude=xx,latitude=yy)
        uv=np.stack([sub[k].transpose("time","latitude","longitude").values for k in ("uo","vo")],axis=1).astype("float32")
        mask=np.isfinite(uv).all(axis=(0,1))
        if not mask[n//2,n//2]:
            raise ValueError("Initial cell not wet")
        gx,gy=np.meshgrid((xx-lon)*111.195*np.cos(np.deg2rad(lat)),(yy-lat)*111.195)
        grid=np.stack([gx,gy]).astype("float32")
        initial=np.exp(-0.5*(gx**2+gy**2)/10**2).astype("float32")
        return np.where(mask[None,None],uv,0),mask,grid,initial
    dx = (xs - lon + 180) % 360 - 180
    i = int(np.argmin(abs(dx)))
    j = int(np.argmin(abs(ys-lat)))
    ii = np.arange(i-n//2, i-n//2+n)
    jj = np.arange(j-n//2, j-n//2+n)
    # First regional experiment: reject boundaries, no periodic wrapping.
    if ii.min()<0 or ii.max()>=len(xs) or jj.min()<0 or jj.max()>=len(ys):
        raise ValueError("Patch crosses grid boundary")
    times = pd.date_range(start, periods=cfg["input_days"], freq="D")
    sub = ds.isel(longitude=slice(ii[0], ii[-1]+1), latitude=slice(jj[0], jj[-1]+1))
    # Explicit interpolation only within available forecast times.
    if times[0] < pd.Timestamp(ds.time.values[0]) or times[-1] > pd.Timestamp(ds.time.values[-1]):
        raise ValueError("Input time outside forecast")
    sub = sub.sel(time=times) if times.isin(ds.time.values).all() else sub.interp(time=times)
    uv = np.stack([sub[k].transpose("time","latitude","longitude").values
                   for k in ("uo","vo")], axis=1).astype("float32")
    mask = np.isfinite(uv).all(axis=(0,1))
    if not mask.any() or not mask[n//2,n//2]:
        raise ValueError("Initial cell not wet")
    # Local tangent-plane coordinates in km.
    gx, gy = np.meshgrid(dx[ii]*111.195*np.cos(np.deg2rad(lat)), (ys[jj]-lat)*111.195)
    grid = np.stack([gx,gy]).astype("float32")
    initial = np.exp(-0.5*(gx**2+gy**2)/10**2).astype("float32")
    return np.where(mask[None,None],uv,0), mask, grid, initial
