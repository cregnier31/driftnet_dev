"""Discrete wet-cell marginal diagnostics. Coordinates are local kilometers."""
import numpy as np


def marginal_metrics(pdf, grid, mask, target, eps=1e-12):
    """One trajectory: pdf (T,H,W), grid (2,H,W), mask (H,W), target (T,2).
    Observations use nearest geometric cell, never nearest *wet* cell.
    HPD regions include all ties at their probability threshold.
    Outside-grid and dry-cell observations count as misses, with floored NLL.
    """
    p = np.asarray(pdf, dtype=np.float64)
    g = np.asarray(grid, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    wet = np.asarray(mask, dtype=bool)
    if p.ndim != 3 or g.shape != (2, *p.shape[1:]) or wet.shape != p.shape[1:] or y.shape != (len(p), 2):
        raise ValueError("Invalid probability/grid/target shapes")
    if not all(np.isfinite(a).all() for a in (p,g,y)) or not wet.any():
        raise ValueError("Nonfinite values or empty wet mask")
    if (p < 0).any() or (p[:, ~wet] > 1e-8).any() or not np.allclose(p.sum((1,2)), 1, atol=1e-5, rtol=0):
        raise ValueError("Invalid probability mass or dry-cell probability")
    if not 0 < eps < 1:
        raise ValueError("eps must be between zero and one")
    p[:, ~wet] = 0
    p /= p.sum((1,2), keepdims=True)
    x, yy = g[0,0,:], g[1,:,0]
    if min(len(x), len(yy)) < 2 or not np.allclose(g[0],x[None,:]) or not np.allclose(g[1],yy[:,None]) or not (np.diff(x)>0).all() or not (np.diff(yy)>0).all():
        raise ValueError("Expected increasing rectilinear local-km grid")
    cols = np.abs(y[:,0,None]-x).argmin(1)
    rows = np.abs(y[:,1,None]-yy).argmin(1)
    def inside(a, v):
        return (a >= v[0]-(v[1]-v[0])/2) & (a <= v[-1]+(v[-1]-v[-2])/2)
    in_grid = inside(y[:,0],x) & inside(y[:,1],yy)
    valid = in_grid & wet[rows,cols]
    t = np.arange(len(p))
    mass = np.where(valid,p[t,rows,cols],0.)
    flat = p.reshape(len(p),-1)
    coords = g.reshape(2,-1).T
    mean = flat @ coords
    dev = coords[None,:,:] - mean[:,None,:]
    cov = np.einsum("ts,tsi,tsj->tij",flat,dev,dev)
    var = np.trace(cov,axis1=1,axis2=2)
    sorted_p = np.sort(flat,axis=1)[:,::-1]
    cumulative = np.cumsum(sorted_p,axis=1)
    out = dict(mean_x_km=mean[:,0], mean_y_km=mean[:,1],
               squared_error_km2=((mean-y)**2).sum(1),
               spread_variance_km2=var, spread_km=np.sqrt(var),
               cov_xx_km2=cov[:,0,0],cov_xy_km2=cov[:,0,1],cov_yy_km2=cov[:,1,1],
               entropy_nats=-(flat*np.log(np.maximum(flat,np.finfo(float).tiny))).sum(1),
               target_mass=mass, nll=-np.log(np.maximum(mass,eps)),
               nll_floored=mass<eps, target_outside=~in_grid, target_dry=in_grid & ~valid,
               target_cell_distance_km=np.hypot(y[:,0]-x[cols],y[:,1]-yy[rows]))
    for level in (.5,.9):
        key = str(int(level*100))
        cutoff_idx = np.minimum((cumulative<level).sum(1),flat.shape[1]-1)
        cutoff = sorted_p[t,cutoff_idx]
        region = (flat>=cutoff[:,None]) & wet.ravel()[None,:]
        out["coverage_"+key] = valid & region[t,rows*p.shape[2]+cols]
        out["region_mass_"+key] = (flat*region).sum(1)
        out["region_cells_"+key] = region.sum(1)
    return out
