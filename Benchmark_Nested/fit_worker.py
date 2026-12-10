"""One modern fit per process. Original models imported read-only."""
import argparse, json, os, random, sys, time, warnings
from pathlib import Path
import numpy as np
from metrics import strict_ctd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent


def atomic_json(path,obj):
    p=Path(path); q=p.with_suffix('.tmp'); q.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); os.replace(q,p)


def normalize(x,y):
    mu=x.mean(axis=0,dtype=np.float64); sd=x.std(axis=0,dtype=np.float64); sd[sd==0]=1
    return (x-mu)/sd,(y-mu)/sd,mu,sd


def cox(job,z,req):
    import pandas as pd
    from scipy.linalg import qr
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceWarning
    x=z['x_train'].astype(np.float64); y=z['x_eval'].astype(np.float64)
    t=z['t_train']; e=z['e_train']; cols=np.flatnonzero(x.std(axis=0)>1e-12)
    if not len(cols): raise ValueError('No nonconstant features')
    x,y,mu,sd=normalize(x[:,cols],y[:,cols]); _,r,piv=qr(x,mode='economic',pivoting=True)
    d=np.abs(np.diag(r)); tol=max(x.shape)*np.finfo(float).eps*d[0]; keep=np.sort(piv[:int(np.sum(d>tol))]); x=x[:,keep]; y=y[:,keep]
    names=['x%d'%i for i in cols[keep]]
    df=pd.DataFrame(x,columns=names); df['time']=t; df['event']=e
    m=CoxPHFitter(penalizer=0.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); m.fit(df,duration_col='time',event_col='event')
    for w in caught: print('Cox warning:',w.message,flush=True)
    if any(issubclass(w.category,ConvergenceWarning) for w in caught):
        raise RuntimeError('Unpenalized Cox convergence warning; inspect log. No automatic penalization.')
    train=np.asarray(m.predict_log_partial_hazard(pd.DataFrame(x,columns=names))).reshape(-1)
    test=np.asarray(m.predict_log_partial_hazard(pd.DataFrame(y,columns=names))).reshape(-1)
    np.savez(job/'normalizer.npz',offset=mu,scale=sd,nonconstant=cols,qr_keep=keep)
    np.savez(job/'weights.npz',coef=m.params_.values,centering=x.mean(axis=0),feature_indices=cols[keep]);
    m.summary.to_csv(job/'cox_coefficients.csv'); m.baseline_cumulative_hazard_.to_csv(job/'cox_lifelines_baseline.csv')
    np.savez(job/'prediction.npz',risk_train=train,risk_eval=test)
    return {'best_step':0,'best_valid':None,'history':[],'parameters':len(names),'warnings':[str(w.message) for w in caught]}


def neural(job,z,req):
    import torch
    torch.set_num_threads(req['threads']); torch.set_num_interop_threads(1)
    seed=req['seed']; random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    # Explicit module isolation; legacy training scripts are not executed.
    is_kan=req['family'].startswith('kan')
    source=ROOT/('DeepHit-KAN/DeepHit' if is_kan else 'DeepHit-MLP/DeepHit_ctd')
    sys.path.insert(0,str(source))
    if is_kan:
        from class_DeepHit import Model_DeepHit
        if req['family']=='kan1l': from get_main_CTD_1L import get_network_settings
        else: from get_main_CTD_MULTI import get_network_settings
        from import_data import fit_normalizer,apply_normalizer,f_get_fc_mask2,f_get_fc_mask3
    else:
        from class_DeepHit_MLP_FINAL import Model_DeepHit
        from get_main_MLP_FINAL import get_network_settings
        from import_data_MLP_FINAL import fit_normalizer,apply_normalizer,f_get_fc_mask2,f_get_fc_mask3
    hp=req['hp']; categories=req['categories']; dims={'x_dim':z['x_train'].shape[1],'num_Event':1,'num_Category':categories}
    normalizer=fit_normalizer(z['x_train'],norm_mode='standard'); x=apply_normalizer(z['x_train'],normalizer); y=apply_normalizer(z['x_eval'],normalizer)
    np.savez(job/'normalizer.npz',**normalizer)
    t=z['t_train'].reshape(-1,1); e=z['e_train'].reshape(-1,1)
    m=Model_DeepHit(dims,get_network_settings(hp,seed=seed)); opt=torch.optim.Adam(m.parameters(),lr=hp['lr_train'])
    def tensor(a): return torch.tensor(a,dtype=torch.float32)
    def predict(a):
        chunks=[]
        for start in range(0,len(a),req['predict_batch']):
            v=m.predict(tensor(a[start:start+req['predict_batch']])).detach().cpu().numpy()
            if v.ndim!=3 or v.shape[1:]!=(1,categories) or not np.isfinite(v).all() or np.any(v<0) or not np.allclose(v.sum(axis=(1,2)),1,atol=2e-5): raise RuntimeError('Invalid PMF')
            chunks.append(v[:,0,:])
        return np.concatenate(chunks,axis=0)
    inner=req['mode']=='inner'; best=-1.; best_step=0; patience=0; history=[]; avg=0.; count=0
    steps=req['steps']; val_every=req['validation_every']; grid_stop=4000; grid_freq=400
    # Preserve the 8000-step original grid schedule, including in shorter refits.
    for itr in range(steps):
        if inner and patience>=5: break
        idx=np.random.choice(len(x),hp['mb_size'],replace=False)
        tt=t[idx]; ee=e[idx]
        # Original mask builders applied lazily, mathematically identical to slicing full masks.
        m1=f_get_fc_mask2(tt,ee,1,categories); m2=f_get_fc_mask3(tt,-1,categories)
        if is_kan and itr<grid_stop and itr%grid_freq==0:
            gi=np.random.choice(len(x),min(256,len(x)),replace=False); m.update_grids(tensor(x[gi]))
        loss=float(m.train_step(tensor(x[idx]),tensor(tt),tensor(ee),tensor(m1),tensor(m2),hp['alpha'],hp['beta'],hp['gamma'],opt))
        if not np.isfinite(loss): raise RuntimeError('Nonfinite loss')
        avg+=loss; count+=1; step=itr+1
        if step%val_every==0 or step==steps:
            row={'step':step,'loss':avg/count}; avg=0.;count=0
            if inner:
                p=predict(y); v=strict_ctd(z['t_eval'],z['e_eval'],cif=np.cumsum(p,axis=1))['ctd']; row['valid_ctd']=v
                if v>best:
                    best=v; best_step=step; patience=0; torch.save(m.state_dict(),job/'weights.pt')
                else: patience+=1
                row['best_valid']=best; row['patience']=patience
            history.append(row); print(json.dumps(row),flush=True)
    if inner:
        if best_step<=0: raise RuntimeError('No valid checkpoint')
    else:
        best_step=steps; torch.save(m.state_dict(),job/'weights.pt')
    try: state=torch.load(job/'weights.pt',map_location='cpu',weights_only=True)
    except TypeError: state=torch.load(job/'weights.pt',map_location='cpu')
    m.load_state_dict(state)
    p=predict(y); np.savez_compressed(job/'prediction.npz',pmf_eval=p)
    return {'best_step':best_step,'best_valid':best if inner else None,'history':history,'parameters':sum(p.numel() for p in m.parameters() if p.requires_grad)}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('job',type=Path); args=ap.parse_args(); job=args.job.resolve()
    req=json.loads((job/'request.json').read_text(encoding='utf-8')); z=np.load(job/'input.npz',allow_pickle=False)
    os.chdir(job); start=time.perf_counter()
    result=cox(job,z,req) if req['family']=='cox' else neural(job,z,req)
    result['elapsed_s']=time.perf_counter()-start; atomic_json(job/'worker_result.json',result)
if __name__=='__main__': main()
