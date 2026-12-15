"""Predict observation-seeded trajectories from one forecast cycle."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
import xarray as xr
import yaml
from benchmark import make_model
from source import open_forecast, patch

def observations(path):
    if Path(path).suffix.lower()=='.csv':
        df=pd.read_csv(path,dtype={'particle_id':str})
    else:
        with xr.open_dataset(path) as ds:
            names=['particle_id','time','lon','lat']
            if any(k not in ds for k in names):
                raise ValueError('Observation NetCDF needs particle_id,time,lon,lat')
            dim=ds.lon.dims
            if len(dim)!=1 or any(ds[k].dims!=dim for k in names):
                raise ValueError('Expected one-dimensional release observations')
            df=pd.DataFrame({k:ds[k].values for k in names})
    if df.empty or not {'particle_id','time','lon','lat'}.issubset(df.columns):
        raise ValueError('Expected nonempty particle_id,time,lon,lat table')
    df=df[['particle_id','time','lon','lat']].copy()
    if df.isna().any().any(): raise ValueError('Missing observation values')
    df['time']=pd.to_datetime(df.time,utc=True).dt.tz_localize(None)
    df['particle_id']=df.particle_id.astype(str)
    if df.duplicated(['particle_id','time']).any(): raise ValueError('Duplicate release IDs/times')
    if not np.isfinite(df[['lon','lat']].to_numpy(dtype=float)).all(): raise ValueError('Nonfinite coordinates')
    if not df.lat.between(-89.9,89.9).all() or not df.lon.between(-180,360).all(): raise ValueError('Invalid coordinates')
    df['lon']=(df.lon+180)%360-180
    return df

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',required=True)
    p.add_argument('--system',required=True)
    p.add_argument('--source-config',required=True,help='Exact YAML used to prepare this system cache')
    p.add_argument('--forecast',required=True,help='Single local or S3 Zarr forecast')
    p.add_argument('--observations',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--batch-size',type=int,default=4)
    a=p.parse_args()
    if a.batch_size<1: p.error('Positive batch size required')
    out=Path(a.output)
    if out.exists(): raise FileExistsError(out)
    run=Path(a.run)
    opts=SimpleNamespace(**json.loads((run/'args.json').read_text()))
    if opts.method!='paper2025': raise ValueError('This interface currently supports paper2025 checkpoints')
    cfg=yaml.safe_load(Path(opts.config).read_text())
    if a.system not in cfg['caches']: raise ValueError('System not in training configuration')
    prep=yaml.safe_load(Path(a.source_config).read_text())
    source=dict(prep['source'])
    days=opts.days
    if source['step_hours']!=6 or source['input_days']<days: raise ValueError('Incompatible preprocessing horizon')
    # Preserve full training-cache mask, then truncate currents as in benchmark.py.
    with np.load(Path(cfg['training']['baseline_pretrained'])/'normalization.npz') as f:
        mean,std=f['mean'],f['std']
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any(): raise ValueError('Invalid normalization')
    idx=pd.read_csv(run/'index.csv')
    sample=idx.loc[idx.system==a.system,'path'].iloc[0]
    with np.load(sample) as f:
        expected=f['uv'].shape
    if expected!=(source['input_days'],2,source['patch_size'],source['patch_size']):
        raise ValueError('Source config does not match training cache shape')
    torch.set_num_threads(cfg['training'].get('threads',4))
    net=make_model(opts).to(a.device)
    net.load_state_dict(torch.load(run/'best.pt',map_location='cpu',weights_only=True))
    net.eval()
    obs=observations(a.observations)
    xy=np.empty((len(obs),4*days+1,2),dtype=np.float64)
    xy[:,0]=0
    with open_forecast(a.forecast,source) as ds:
        first=pd.Timestamp(ds.time.values[0])
        if not (obs.time==first).all():
            raise ValueError('All releases must match first forecast timestamp, as in training')
        for offset in range(0,len(obs),a.batch_size):
            batch=[]
            for row in obs.iloc[offset:offset+a.batch_size].itertuples():
                west,east,south,north=prep['data']['region']
                if not (west<=row.lon<=east and south<=row.lat<=north):
                    raise ValueError(f'{row.particle_id}: outside training region')
                try:
                    uv,mask,grid,initial=patch(ds,row.time,row.lon,row.lat,source)
                except ValueError as exc:
                    raise ValueError(f'{row.particle_id}: {exc}') from exc
                uv=np.where(mask[None,None],(uv-mean)/std,0).astype('float32')
                batch.append((uv[:days],initial,mask,grid))
            tensors=[torch.from_numpy(np.stack(v)).to(a.device) for v in zip(*batch)]
            pred=net(*tensors).cpu().numpy()
            if pred.shape!=(len(batch),4*days,2) or not np.isfinite(pred).all():
                raise RuntimeError('Invalid model predictions')
            xy[offset:offset+len(batch),1:]=pred
            print(f'{offset+len(batch)}/{len(obs)} releases',flush=True)
    lon=(obs.lon.to_numpy()[:,None]+xy[:,:,0]/(111.195*np.cos(np.deg2rad(obs.lat.to_numpy()[:,None])))+180)%360-180
    lat=obs.lat.to_numpy()[:,None]+xy[:,:,1]/111.195
    times=obs.time.to_numpy(dtype='datetime64[ns]')[:,None]+np.arange(4*days+1)[None,:]*np.timedelta64(6,'h')
    result=xr.Dataset(
        data_vars={'trajectory_id':('trajectory',np.array([str(i) for i in range(len(obs))])),
                   'particle_id':('trajectory',obs.particle_id.to_numpy(dtype=str)),
                   'longitude':(('trajectory','obs'),lon),
                   'latitude':(('trajectory','obs'),lat),
                   'time':(('trajectory','obs'),times),
                   'x_km':(('trajectory','obs'),xy[:,:,0]),
                   'y_km':(('trajectory','obs'),xy[:,:,1])},
        coords={'obs':np.arange(4*days+1),'lead_hours':('obs',np.arange(4*days+1)*6)},
        attrs={'featureType':'trajectory','model':'DriftNet','run':str(run),'system':a.system,
               'forecast':a.forecast,'source_config':a.source_config,'forecast_days':days})
    result.trajectory_id.attrs['cf_role']='trajectory_id'
    result.longitude.attrs.update(standard_name='longitude',units='degrees_east')
    result.latitude.attrs.update(standard_name='latitude',units='degrees_north')
    result.time.attrs['standard_name']='time'
    result.x_km.attrs['units']='km'
    result.y_km.attrs['units']='km'
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_name(out.name+'.tmp')
    result.to_netcdf(tmp)
    tmp.replace(out)
    print(out,flush=True)

if __name__=='__main__':
    main()
