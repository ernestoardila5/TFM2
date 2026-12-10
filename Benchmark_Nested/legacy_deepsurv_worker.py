# Compatible with the historical Python 2/3 Theano/Lasagne container.
from __future__ import print_function
import os,sys,json,random,time
import numpy as np
import lasagne
import theano
sys.path.insert(0, '/DeepSurv')
from deepsurv import deep_surv


def score(t,e,r,first_event):
    n=w=0
    for i in np.flatnonzero(e==1):
        j=t>t[i]; n+=int(j.sum())
        if t[i]>=first_event: w+=int((r[i]>r[j]).sum())
    if not n: raise RuntimeError('No comparable pairs')
    return float(w)/n


def main():
    start=time.time(); job=sys.argv[1]
    with open(os.path.join(job,'request.json')) as f: req=json.load(f)
    z=np.load(os.path.join(job,'input.npz'))
    seed=int(req['seed']); np.random.seed(seed); random.seed(seed); lasagne.random.set_rng(np.random.RandomState(seed))
    h=req['hp']; m=deep_surv.DeepSurv(**h)
    train={'x':z['x_train'].astype(np.float32),'t':z['t_train'].astype(np.float32),'e':z['e_train'].astype(np.int32)}
    x,e,t=m.prepare_data(train)
    # Same original model loss and Adam graph. Historical train() does not
    # update the shared LR (it rebinds a Python variable); retain effective LR.
    lr=theano.shared(np.array(m.learning_rate,dtype=np.float32))
    train_fn,_=m._get_train_valid_fn(L1_reg=m.L1_reg,L2_reg=m.L2_reg,learning_rate=lr,
        momentum=np.array(0,dtype=np.float32),update_fn=lasagne.updates.adam)
    risk_fn=theano.function([m.X],m.risk(deterministic=True))
    inner=req['mode']=='inner'; best=-1.; best_epoch=0; best_params=None; history=[]
    for i in range(1,int(req['steps'])+1):
        loss=float(train_fn(x,e))
        if not np.isfinite(loss): raise RuntimeError('Nonfinite DeepSurv loss')
        if inner and (i % int(req['validation_every'])==0 or i==int(req['steps'])):
            r=np.asarray(risk_fn(z['x_eval'])).reshape(-1)
            if not np.isfinite(r).all(): raise RuntimeError('Nonfinite DeepSurv risk')
            v=score(z['t_eval'],z['e_eval'],r,np.min(train['t'][train['e']==1]))
            history.append({'step':i,'loss':loss,'valid_ctd':v})
            if v>best:
                best=v; best_epoch=i; best_params=[p.get_value().copy() for p in m.params]
            print('DeepSurv epoch',i,'loss',loss,'Ctd',v); sys.stdout.flush()
        elif not inner and (i%100==0 or i==int(req['steps'])):
            history.append({'step':i,'loss':loss})
            print('DeepSurv epoch',i,'loss',loss); sys.stdout.flush()
    if inner:
        if best_params is None: raise RuntimeError('No checkpoint')
        for p,a in zip(m.params,best_params): p.set_value(a)
    else: best_epoch=int(req['steps'])
    params=[p.get_value() for p in m.params]
    if not all(np.isfinite(p).all() for p in params): raise RuntimeError('Nonfinite parameters')
    np.savez(os.path.join(job,'weights.npz'),**dict(('p%d'%i,p) for i,p in enumerate(params)))
    np.savez(os.path.join(job,'prediction.npz'),risk_train=np.asarray(risk_fn(z['x_train'])).reshape(-1),risk_eval=np.asarray(risk_fn(z['x_eval'])).reshape(-1))
    with open(os.path.join(job,'worker_result.json'),'w') as f:
        json.dump({'best_step':best_epoch,'best_valid':best if inner else None,'history':history,'parameters':sum(int(p.size) for p in params),'elapsed_s':time.time()-start},f,allow_nan=False)
if __name__=='__main__': main()
