"""Place in training/. Uses existing model.py, model_oceanix.py and train.py."""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler
import yaml
from model import DriftNet
from model_oceanix import OceanixDriftNet
from train import Samples
from model_driftnet2025 import DriftNet2025
from losses import paper2025_loss

class ADTSamples(Samples):
    def __init__(self, rows, mean, std, root, system, mode, adt_mean, adt_std):
        super().__init__(rows, mean, std)
        sat = pd.read_csv(Path(root)/system/'index.csv')
        keys = ['path','split','cycle','particle_id']
        if sat.path.duplicated().any(): raise ValueError('Duplicate satellite paths')
        joined = rows[keys].merge(sat[keys+['satellite_path']], on=keys, how='left', validate='one_to_one')
        if joined.satellite_path.isna().any(): raise ValueError(f'Missing satellite matches: {system}')
        self.satellite = joined.satellite_path.tolist()
        self.mode, self.adt_mean, self.adt_std = mode, adt_mean, adt_std
    def __getitem__(self, i):
        b = super().__getitem__(i)
        with np.load(self.satellite[i]) as f:
            key = 'geo' if self.mode in ('geostrophic','geostrophic_only') else 'adt'
            z, valid = f[key], f[key+'_valid'].astype(bool)
        if z.shape != (6,2 if self.mode in ('geostrophic','geostrophic_only') else 1,*b['uv'].shape[-2:]) or valid.shape != z.shape:
            raise ValueError('Invalid ADT shape')
        if not np.isfinite(z[valid]).all() or np.any(valid & ~b['mask'].numpy()[None,None]):
            raise ValueError('Invalid ADT values or mask')
        z = np.where(valid,(z-self.adt_mean)/self.adt_std,0).astype('float32')
        if self.mode == 'persistent': z = np.repeat(z[:1],6,axis=0)
        b['uv'] = torch.from_numpy(z) if self.mode=='geostrophic_only' else torch.cat((b['uv'][:6],torch.from_numpy(z)),dim=1)
        return b

class CombinedSatelliteSamples(ADTSamples):
    def __init__(self, rows, mean, std, adt_root, geo_root, system, adt_mean, adt_std, geo_mean, geo_std):
        super().__init__(rows, mean, std, adt_root, system, 'daily', adt_mean, adt_std)
        geo = pd.read_csv(Path(geo_root)/system/'index.csv')
        keys = ['path','split','cycle','particle_id']
        if geo.path.duplicated().any(): raise ValueError('Duplicate geostrophic paths')
        joined = rows[keys].merge(geo[keys+['satellite_path']], on=keys, how='left', validate='one_to_one')
        if joined.satellite_path.isna().any(): raise ValueError(f'Missing geostrophic matches: {system}')
        self.geo_paths = joined.satellite_path.tolist()
        self.geo_mean, self.geo_std = geo_mean, geo_std
    def __getitem__(self, i):
        b = super().__getitem__(i)
        with np.load(self.geo_paths[i]) as f:
            z, valid = f['geo'], f['geo_valid'].astype(bool)
        if z.shape != (6,2,*b['uv'].shape[-2:]) or valid.shape != z.shape:
            raise ValueError('Invalid geostrophic shape')
        if not np.isfinite(z[valid]).all() or np.any(valid & ~b['mask'].numpy()[None,None]):
            raise ValueError('Invalid geostrophic values or mask')
        z = np.where(valid,(z-self.geo_mean)/self.geo_std,0).astype('float32')
        b['uv'] = torch.cat((b['uv'],torch.from_numpy(z)),dim=1)
        return b

class CNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(45,width,3,padding=1),nn.LeakyReLU(),nn.Conv2d(width,width,3,padding=1),nn.LeakyReLU(),nn.Conv2d(width,36,3,padding=1))
    def forward(self,uv,initial,mask,grid):
        b,d,_,h,w=uv.shape
        x=torch.cat([uv,initial[:,None,None].expand(-1,d,-1,-1,-1),mask[:,None,None].expand(-1,d,-1,-1,-1).to(uv.dtype),torch.ones_like(uv[:,:,:1])],2)
        x=torch.cat([x,x.new_zeros(b,9-d,5,h,w)],1)
        z=self.net(x.reshape(b,45,h,w))[:,:4*d]
        p=z.masked_fill(~mask[:,None].bool(),float('-inf')).flatten(2).softmax(-1)
        return torch.einsum('bts,bcs->btc',p,grid.flatten(2))

class LSTM(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.rnn=nn.LSTM(4*4*4,width,batch_first=True)
        self.head=nn.Linear(width,8)
    def forward(self,uv,initial,mask,grid):
        b,d,_,h,w=uv.shape
        x=torch.cat([uv,initial[:,None,None].expand(-1,d,-1,-1,-1),mask[:,None,None].expand(-1,d,-1,-1,-1).to(uv.dtype)],2)
        x=nn.functional.adaptive_avg_pool2d(x.reshape(b*d,4,h,w),(4,4)).reshape(b,d,64)
        y,_=self.rnn(x)
        return self.head(y).reshape(b,4*d,2)

def origin(batch):
    return torch.zeros_like(batch['target'][:,0])

def quantities(pred,target,start):
    dist=(pred-target).norm(dim=-1)
    path=torch.cat([start[:,None],target],1).diff(dim=1).norm(dim=-1).cumsum(1)
    denom=path.sum(1)
    # Liu-Weisberg normalized cumulative separation; undefined for stationary tracks.
    liu=dist.sum(1)/denom.clamp_min(1e-6)
    return dist,liu,denom>1e-6

def loss_fn(pred,b,kind,scale,weight):
    if kind in ('paper2025','paper2025_normalized'):
        return paper2025_loss(pred,b['target'],scale if kind.endswith('normalized') else None)
    dist,liu,valid=quantities(pred,b['target'],origin(b))
    mse=dist.square().mean()/scale**2
    sep=dist.mean()/scale
    endpoint=dist[:,-1].mean()/scale
    l=liu[valid].mean() if valid.any() else mse*0
    return {'mse':mse,'separation':sep,'liu':l,'combined':mse+weight*(sep+endpoint+l)}[kind]

def make_model(a):
    if a.method=='paper2025': return DriftNet2025(features=a.width,input_channels=2+{'none':0,'persistent':1,'daily':1,'geostrophic':2,'geostrophic_only':0,'combined':3}[getattr(a,'adt_mode','none')])
    if a.method=='cnn': return CNN(a.width)
    if a.method=='lstm': return LSTM(a.width)
    if a.method=='sequential': return DriftNet(hidden=a.width)
    return OceanixDriftNet(features=a.width,recurrent_hidden=a.hidden)

def predict(net,b):
    if isinstance(net,DriftNet): net.steps=4*b['uv'].shape[1]
    return net(b['uv'],b['initial'],b['mask'],b['grid'])

def truncate(b, days=6):
    b=dict(b); b['uv']=b['uv'][:,:days]; b['target']=b['target'][:,:4*days];
    if b['uv'].shape[1]!=days or b['target'].shape[1]!=4*days: raise ValueError('Insufficient horizon for requested benchmark')
    return b

@torch.no_grad()
def evaluate(net, datasets, split, batch_size, days=6, objective=None):
    net.eval(); rows=[]
    device=next(net.parameters()).device
    print(f'Evaluating {split}',flush=True)
    for (s,k),ds in datasets.items():
        if k!=split: continue
        offset=0
        for b in DataLoader(ds,batch_size=batch_size):
            b=truncate(b,days); gpu_batch={k:v.to(device) for k,v in b.items()}; pred=predict(net,gpu_batch).cpu(); dist,liu,valid=quantities(pred,b['target'],origin(b))
            acp=autocorrelation(pred); act=autocorrelation(b['target'])
            for i in range(len(dist)):
                x=dist[i]; q=float(liu[i]) if valid[i] else float('nan')
                rows.append(dict(system=s,path=ds.paths[offset+i],fde_km=float(x[-1]),ade_km=float(x.mean()),mse_km2=float(x.square().mean()),liu_error=q,liu_skill=max(0,1-q) if valid[i] else float('nan'),**{f'd{i+1:02d}_km':float(v) for i,v in enumerate(x)}, **{f'ac_{kind}_{axis}_{lag}':float(ac[i,lag,j]) for kind,ac in [('pred',acp),('ref',act)] for j,axis in enumerate(('u','v')) for lag in range(ac.shape[1])}))
            offset+=len(dist)
    return pd.DataFrame(rows)

def autocorrelation(trajectory):
    # Explicit local convention: uncentered, energy-normalized, biased ACF.
    v=torch.cat([torch.zeros_like(trajectory[:,:1]),trajectory],1).diff(dim=1)
    energy=v.square().sum(1)
    return torch.stack([(v[:,:v.shape[1]-lag]*v[:,lag:]).sum(1)/energy.clamp_min(1e-12) for lag in range(v.shape[1])],1).masked_fill(energy[:,None,:]<=1e-12,float('nan'))

def summarize(df):
    z=df.groupby('system')[['fde_km','ade_km','mse_km2','liu_error','liu_skill']].mean(); z['rmse_km']=np.sqrt(z.pop('mse_km2'));  
    for axis in ('u','v'):
        pcols=[c for c in df if c.startswith(f'ac_pred_{axis}_')]; rcols=[c.replace('ac_pred_','ac_ref_') for c in pcols]
        for system,g in df.groupby('system'):
            p=g[pcols].to_numpy(); r=g[rcols].to_numpy(); valid=np.isfinite(p)&np.isfinite(r); p=np.where(valid,p,np.nan); r=np.where(valid,r,np.nan)
            z.loc[system,f'delta_R_{axis}']=np.nanmean(np.abs(np.nanmean(p,axis=0)-np.nanmean(r,axis=0)))
    return z

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='training/config_e05_oceanix_cpu.yaml'); p.add_argument('--method',choices=['cnn','lstm','sequential','oceanix','paper2025'],required=True); p.add_argument('--width',type=int,required=True); p.add_argument('--hidden',type=int,default=12); p.add_argument('--loss',choices=['mse','separation','liu','combined','paper2025','paper2025_normalized'],default='mse'); p.add_argument('--scale',type=float,default=25); p.add_argument('--weight',type=float,default=0.25); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',required=True); p.add_argument('--checkpoint'); p.add_argument('--selection',choices=['mse','objective'],default='mse'); p.add_argument('--days',type=int,choices=[6,9],default=6); p.add_argument('--epochs',type=int); p.add_argument('--lr',type=float); p.add_argument('--device',choices=['cpu','cuda','auto'],default='cpu'); p.add_argument('--log-every',type=int,default=20); p.add_argument('--batch-size',type=int); p.add_argument('--batches-per-system',type=int); p.add_argument('--scheduler',choices=['none','plateau'],default='none'); p.add_argument('--lr-factor',type=float,default=0.5); p.add_argument('--lr-patience',type=int,default=10); p.add_argument('--lr-threshold',type=float,default=1e-3); p.add_argument('--min-lr',type=float,default=1e-6); p.add_argument('--adt-mode',choices=['none','persistent','daily','geostrophic','geostrophic_only','combined'],default='none'); p.add_argument('--adt-root',default='training/cache_aviso'); p.add_argument('--geo-root',default='training/cache_geostrophic'); a=p.parse_args()
    if a.adt_mode!='none' and (a.method!='paper2025' or a.days!=6): p.error('ADT requires paper2025 and six days')
    if not (0<a.lr_factor<1 and a.lr_patience>=0 and 0<=a.lr_threshold<1 and a.min_lr>=0): p.error('Invalid scheduler parameters')
    if any(v is not None and v<=0 for v in (a.log_every,a.batch_size,a.batches_per_system)): p.error('batch and logging options must be positive')
    device=torch.device('cuda' if a.device=='auto' and torch.cuda.is_available() else 'cpu' if a.device=='auto' else a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA requested but unavailable')
    print('device',device,torch.cuda.get_device_name(0) if device.type=='cuda' else '',flush=True)
    cfg=yaml.safe_load(Path(a.config).read_text()); t=cfg['training']; t['epochs']=a.epochs if a.epochs is not None else t['epochs']; t['lr']=a.lr if a.lr is not None else t['lr']; torch.manual_seed(a.seed); rng=np.random.default_rng(a.seed); torch.set_num_threads(t.get('threads',4))
    if a.batch_size is not None: t['batch_size']=a.batch_size
    if a.batches_per_system is not None: t['batches_per_system']=a.batches_per_system
    with np.load(Path(t['baseline_pretrained'])/'normalization.npz') as f: mean,std=f['mean'],f['std']
    frames=[]
    for s,c in cfg['caches'].items():
        x=pd.read_csv(Path(c)/'index.csv'); x['system']=s; frames.append(x)
    idx=pd.concat(frames,ignore_index=True)
    if idx.groupby('cycle').split.nunique().gt(1).any(): raise ValueError('cycle leakage')
    ds={(s,k):Samples(idx[(idx.system==s)&(idx.split==k)],mean,std) for s in cfg['caches'] for k in ('train','val','test')}
    if a.adt_mode!='none':
        with np.load(Path(a.adt_root)/'normalization.npz') as f:
            adt_mean,adt_std=np.asarray(f['mean']),np.asarray(f['std'])
        channels=2 if a.adt_mode in ('geostrophic','geostrophic_only') else 1
        if adt_mean.size!=channels or adt_std.size!=channels: raise ValueError('Wrong satellite normalization channels')
        adt_mean,adt_std=adt_mean.reshape(1,channels,1,1),adt_std.reshape(1,channels,1,1)
        if not np.isfinite([adt_mean,adt_std]).all() or np.any(adt_std<=0): raise ValueError('Invalid ADT normalization')
        if a.adt_mode=='combined':
            with np.load(Path(a.geo_root)/'normalization.npz') as f:
                geo_mean,geo_std=np.asarray(f['mean']),np.asarray(f['std'])
            if geo_mean.size!=2 or geo_std.size!=2: raise ValueError('Wrong geostrophic normalization channels')
            geo_mean,geo_std=geo_mean.reshape(1,2,1,1),geo_std.reshape(1,2,1,1)
            if not np.isfinite([geo_mean,geo_std]).all() or np.any(geo_std<=0): raise ValueError('Invalid geostrophic normalization')
            ds={(s,k):CombinedSatelliteSamples(idx[(idx.system==s)&(idx.split==k)],mean,std,a.adt_root,a.geo_root,s,adt_mean,adt_std,geo_mean,geo_std) for s in cfg['caches'] for k in ('train','val','test')}
            print('Geostrophic mean',geo_mean,'std',geo_std,flush=True)
        else:
            ds={(s,k):ADTSamples(idx[(idx.system==s)&(idx.split==k)],mean,std,a.adt_root,s,a.adt_mode,adt_mean,adt_std) for s in cfg['caches'] for k in ('train','val','test')}
        print('ADT mode',a.adt_mode,'mean',adt_mean,'std',adt_std,flush=True)
    out=Path(a.output); out.mkdir(parents=True,exist_ok=False); (out/'args.json').write_text(json.dumps(vars(a),indent=2)); idx.to_csv(out/'index.csv',index=False)
    if a.adt_mode!='none': np.savez(out/'adt_normalization.npz',mean=adt_mean,std=adt_std)
    if a.adt_mode=='combined': np.savez(out/'geo_normalization.npz',mean=geo_mean,std=geo_std)
    net=make_model(a).to(device); print('parameters',sum(x.numel() for x in net.parameters()),flush=True)
    if a.checkpoint: net.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True))
    else:
        opt=torch.optim.Adam(net.parameters(),lr=t['lr'],betas=(.5,.999)); bs=t['batch_size']; systems=list(cfg['caches']); n=t.get('batches_per_system') or math.ceil(sum(len(ds[s,'train']) for s in systems)/(len(systems)*bs)); best=float('inf'); hist=[]
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=a.lr_factor,patience=a.lr_patience,threshold=a.lr_threshold,threshold_mode='rel',min_lr=a.min_lr) if a.scheduler=='plateau' else None
        if scheduler is not None and a.min_lr>t['lr']: p.error('Minimum LR exceeds initial LR')
        for epoch in range(t['epochs']):
            net.train(); loaders={s:iter(DataLoader(ds[s,'train'],batch_size=bs,sampler=RandomSampler(ds[s,'train'],replacement=True,num_samples=n*bs))) for s in systems}; order=np.repeat(systems,n); rng.shuffle(order)
            start=time.perf_counter(); running=0.0
            # Online training metrics: sampled batches before each optimizer update.
            totals=torch.zeros(5,device=device,dtype=torch.float64)
            print(f'epoch {epoch+1}/{t["epochs"]}: {len(order)} batches',flush=True)
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
            for step,s in enumerate(order,1):
                b={k:v.to(device) for k,v in truncate(next(loaders[s]),a.days).items()}; pred=predict(net,b); loss=loss_fn(pred,b,a.loss,a.scale,a.weight)
                with torch.no_grad():
                    d,q,valid=quantities(pred.detach(),b['target'],origin(b))
                    totals+=torch.stack([d.square().sum(),d.new_tensor(d.numel()),torch.where(valid,q,0).sum(),valid.sum().to(d.dtype),d.new_tensor(len(d))]).double()
                if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1); opt.step()
                running+=loss.detach().item()
                if step==1 or step%a.log_every==0 or step==len(order):
                    elapsed=time.perf_counter()-start; eta=elapsed/step*(len(order)-step)
                    mem=f' peak_vram_MiB={torch.cuda.max_memory_allocated()/2**20:.0f}' if device.type=='cuda' else ''
                    print(f'epoch={epoch+1} batch={step}/{len(order)} ({100*step/len(order):.1f}%) loss={running/step:.6g} elapsed_s={elapsed:.1f} train_eta_s={eta:.1f}{mem}',flush=True)
            val=evaluate(net,ds,'val',bs,a.days); mse_score=val.groupby('system').mse_km2.mean().mean()
            groups=val.groupby('system')
            m=mse_score/(1 if a.loss=='paper2025' else a.scale**2)
            l=groups.liu_error.mean().fillna(0).mean()
            sep=groups.ade_km.mean().mean()/a.scale
            end=groups.fde_km.mean().mean()/a.scale
            objective={'mse':m,'separation':sep,'liu':l,'combined':m+a.weight*(sep+end+l),'paper2025':0.6*m+0.4*l,'paper2025_normalized':0.6*m+0.4*l}[a.loss]
            score=objective if a.selection=='objective' else mse_score
            sq,count,lsum,lcount,_=totals.cpu().tolist()
            row={'epoch':epoch+1,'val_mse_km2':mse_score,'val_objective':objective,
                 'train_mse_km2':sq/count,'train_liu_error':lsum/lcount if lcount else float('nan'),
                 'train_objective':running/len(order),'val_liu_error':l,
                 'val_ade_km':sep*a.scale,'val_fde_km':end*a.scale,
                 'learning_rate':opt.param_groups[0]['lr'],'epoch_seconds':time.perf_counter()-start}
            for system,g in groups:
                for metric in ('mse_km2','ade_km','fde_km','liu_error','liu_skill'):
                    row[f'val_{system}_{metric}']=g[metric].mean()
            if scheduler is not None:
                scheduler.step(float(objective))
                if opt.param_groups[0]['lr']!=row['learning_rate']:
                    print(f"LR reduced: {row['learning_rate']:.6g} -> {opt.param_groups[0]['lr']:.6g}",flush=True)
            row['next_learning_rate']=opt.param_groups[0]['lr']
            hist.append(row)
            tmp=out/'history.csv.tmp'; pd.DataFrame(hist).to_csv(tmp,index=False); tmp.replace(out/'history.csv'); print(row,flush=True)
            torch.save(net.state_dict(),out/'last.pt')
            if score<best: best=score; torch.save(net.state_dict(),out/'best.pt')
        net.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True))
    for split in ('val','test'):
        df=evaluate(net,ds,split,t['batch_size'],a.days); df.to_csv(out/f'{split}_trajectories.csv',index=False); summarize(df).to_csv(out/f'{split}_summary.csv'); print(split,summarize(df),flush=True)
if __name__=='__main__': main()