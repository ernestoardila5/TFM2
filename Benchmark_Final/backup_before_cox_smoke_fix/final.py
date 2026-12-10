"""Frozen final internal holdout evaluation. No edits to previous experiments."""
import argparse, contextlib, hashlib, importlib.metadata, json, os, sys, time
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
PARENT=ROOT/'Benchmark_Nested'; STAGE2=ROOT/'Benchmark_KAN1L'
PLAN=HERE/'frozen_plan.json'; OUT=HERE/'outputs'/'holdout_v1'; SMOKE=HERE/'outputs'/'smoke_v1'

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write(path,value):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False),encoding='utf-8'); os.replace(tmp,path)

@contextlib.contextmanager
def lock(out):
    out.mkdir(parents=True,exist_ok=True); p=out/'RUNNING.lock'
    fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:
        os.write(fd,str(os.getpid()).encode());os.close(fd);yield
    finally: p.unlink(missing_ok=True)

def load():
    plan=read(PLAN)
    for rel,h in plan['inputs'].items():
        p=ROOT/rel;require(p.is_file() and sha(p)==h,'Frozen input changed/missing: '+rel)
    old=read(PARENT/'outputs'/'nested_v1'/'manifest.json'); stage=read(STAGE2/'outputs'/'kan1l_selection_v1'/'manifest.json')
    require(old['splits']==stage['splits'] and old['sources']==stage['sources'],'Phase manifests differ')
    for rel,h in old['sources'].items(): require((ROOT/rel).is_file() and sha(ROOT/rel)==h,'Original source changed/missing: '+rel)
    for name,h in stage['phase2_sources'].items():require(sha(STAGE2/name)==h,'Phase 2 source changed: '+name)
    require(sys.version==old['environment']['python'],'Use original Python 3.13 interpreter')
    for name,v in old['environment']['packages'].items():require(importlib.metadata.version(name)==v,'Dependency changed: '+name)
    sys.path.insert(0,str(PARENT));import benchmark as b
    require(Path(b.__file__).resolve()==PARENT/'benchmark.py','Wrong benchmark module')
    x,t,e,features=b.load_data();require(len(x)==1981 and int(e.sum())==888 and features==old['features'],'Dataset differs')
    require(b.splits(e)==old['splits'],'Split differs')
    # Model identities and steps independently rederived on development scores.
    import pandas as pd
    a=pd.read_csv(PARENT/'outputs'/'nested_v1'/'all_completed.csv');z=pd.read_csv(STAGE2/'outputs'/'kan1l_selection_v1'/'all_completed.csv')
    require(len(a)==505 and len(z)==480,'Incomplete previous experiment')
    require([m['id'] for m in plan['models']]==['KAN1L_C14','KAN1L_C06','KAN1L_C04','KAN1L_C10','MLP_C01','DeepSurv_C02','KANMulti_C05','Cox'],'Unexpected frozen list')
    for m in plan['models']:
        f,c=m['family'],m['candidate']
        if f=='cox':require(m['steps']==0 and m['hp']=={},'Invalid Cox plan');continue
        d=z if f=='kan1l' else a[(a.family==f)&(a['mode']=='inner')]
        if f!='kan1l' or c==14:
            rank=d.groupby('candidate').ctd.agg(['mean','std']).reset_index().sort_values(['mean','std','candidate'],ascending=[False,True,True]);require(c==int(rank.iloc[0].candidate),'Wrong development winner')
        q=d[d.candidate==c];require(len(q)==15 and int(q.best_step.median())==m['steps'] and abs(q.ctd.mean()-m['inner_mean'])<1e-12,'Frozen steps/score mismatch')
        hp=stage['panel'][c]['hp'] if f=='kan1l' else old['panels'][f][c];require(hp==m['hp'],'Frozen hp mismatch')
    return b,old,plan,x,t,e

def manifest(old,plan,smoke):
    sp=old['splits']; tr,va=(sp['outer'][0]['inner'][0]['train'],sp['outer'][0]['inner'][0]['valid']) if smoke else (sp['development'],sp['reserved_holdout'])
    require(len(set(tr))==len(tr) and len(set(va))==len(va) and not set(tr)&set(va),'Invalid partitions')
    if smoke:require(not set(tr+va)&set(sp['reserved_holdout']),'Smoke overlaps holdout')
    return dict(version=1,mode='smoke' if smoke else 'frozen_holdout',plan_sha256=sha(PLAN),script_sha256=sha(__file__),plan=plan,train_indices=tr,eval_indices=va,categories=old['categories'],threads=old['threads'],predict_batch=old['predict_batch'],environment=old['environment'])

def get_manifest(out,old,plan,smoke,create=False):
    m=manifest(old,plan,smoke);p=out/'manifest.json'
    if p.exists():require(read(p)==m,'Final manifest changed; do not overwrite')
    else:
        require(create,'Run prepare first');write(p,m)
    return m

def request(m,model):
    f=model['family'];steps=model['steps']
    if m['mode']=='smoke' and f!='cox':steps=2
    return dict(family=f,mode='refit',outer=-1,candidate=model['candidate'],inner=None,seed=m['plan']['seed'],hp=model['hp'],steps=steps,validation_every=100 if f=='deepsurv' else 200,categories=m['categories'],threads=m['threads'],predict_batch=m['predict_batch'],train_indices=m['train_indices'],eval_indices=m['eval_indices'])

def signature(out,req):return hashlib.sha256((sha(out/'manifest.json')+json.dumps(req,sort_keys=True)).encode()).hexdigest()

def arrays(req,x,t,e):
    import numpy as np
    tr,va=req['train_indices'],req['eval_indices'];inp=dict(x_train=x[tr],x_eval=x[va],t_train=t[tr],e_train=e[tr]);norm=None
    if req['family']=='deepsurv':
        mu=inp['x_train'].mean(axis=0);sd=inp['x_train'].std(axis=0);sd[sd==0]=1
        norm=dict(offset=mu,scale=sd);inp['x_train']=((inp['x_train']-mu)/sd).astype(np.float32);inp['x_eval']=((inp['x_eval']-mu)/sd).astype(np.float32)
    return inp,norm

def pmf_worker(job):
    # Apply exactly the phase-2 acceptance check to final DeepHit models only.
    import importlib.util
    job=Path(job).resolve();out=next((q for q in (OUT,SMOKE) if job.is_relative_to(q/'jobs')),None)
    require(out is not None and (out/'RUNNING.lock').is_file(),'Invalid final worker path/lock')
    m=read(out/'manifest.json');req=read(job/'request.json');require(req['mode']=='refit' and req['family'] in ('mlp','kan1l','kanmulti'),'Invalid final worker request')
    spec=importlib.util.spec_from_file_location('pmf_policy',STAGE2/'resume_pmf.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
    require(sha(p.SELF)==m['plan']['inputs']['Benchmark_KAN1L/resume_pmf.py'] and sha(p.WORKER)==p.WORKER_SHA,'PMF source changed')
    stats=dict(checked_rows=0,rows_exceeding_old_check=0,max_absolute_sum_error=0.)
    sys.path.insert(0,str(PARENT));sys.argv=[str(p.WORKER),str(job)]
    src=p.replace_once(p.WORKER.read_text(encoding='utf-8'),p.OLD_CHECK,p.NEW_CHECK)
    exec(compile(src,str(p.WORKER),'exec'),dict(__name__='__main__',__file__=str(p.WORKER),check_pmf=p.check_pmf,pmf_stats=stats))
    require(stats['checked_rows']==len(req['eval_indices']),'Refit must predict exactly once')
    write(job/'pmf_validation.json',dict(policy='absolute float64 sum error <=1e-4; unchanged raw PMF',request_sha256=sha(job/'request.json'),**stats))

def check_pmf(p,shape):
    import numpy as np
    require(p.shape==shape and np.isfinite(p).all() and (p>=0).all(),'Invalid PMF')
    worst=float(np.abs(p.sum(axis=1,dtype=np.float64)-1).max());require(worst<=1e-4,'PMF error exceeds frozen tolerance');return worst

def verify_job(b,out,m,model,x,t,e):
    import numpy as np
    req=request(m,model);root=out/'jobs'/model['id'];p=root/'completed.json';r=b.verify_done(p,signature(out,req));require(r is not None,'Missing fitted model: '+model['id'])
    require(r['id']==model['id'] and r['attempt'].startswith('attempt_') and r['attempt'][8:].isdigit(),'Wrong record/attempt')
    expected={'request.json','input.npz','normalizer.npz','prediction.npz','worker_result.json','training.log'}
    expected.add('weights.npz' if req['family'] in ('cox','deepsurv') else 'weights.pt')
    if req['family'] not in ('cox','deepsurv'):expected.add('pmf_validation.json')
    require(expected<=set(r['artifacts']),'Missing required artifacts')
    job=root/r['attempt'];require(read(job/'request.json')==req,'Stored request mismatch')
    inp,norm=arrays(req,x,t,e)
    with np.load(job/'input.npz',allow_pickle=False) as z:
        require(set(z.files)==set(inp),'Unexpected labels/fields in worker input')
        for k,v in inp.items():require(np.array_equal(z[k],v),'Input differs '+k)
    w=read(job/'worker_result.json');require(w['best_step']==req['steps'] and w['best_valid'] is None and r['parameters']==w['parameters'],'Refit steps/checkpoint mismatch')
    require(all('valid_ctd' not in h and np.isfinite(h['loss']) for h in w['history']),'Invalid refit history')
    if req['family'] in ('mlp','kan1l','kanmulti','deepsurv'):
        if norm is None:
            xx=x[req['train_indices']];mu=xx.mean(axis=0,dtype=np.float64);sd=xx.std(axis=0,dtype=np.float64);sd[sd==0]=1;norm=dict(offset=mu,scale=sd)
        with np.load(job/'normalizer.npz',allow_pickle=False) as z:
            for k,v in norm.items():require(np.array_equal(z[k],v),'Normalizer mismatch '+k)
    with np.load(job/'prediction.npz',allow_pickle=False) as z:
        if req['family'] in ('cox','deepsurv'):
            for k,n in [('risk_train',len(req['train_indices'])),('risk_eval',len(req['eval_indices']))]:require(z[k].shape==(n,) and np.isfinite(z[k]).all(),'Invalid risk prediction')
        else:
            worst=check_pmf(z['pmf_eval'],(len(req['eval_indices']),req['categories']));v=read(job/'pmf_validation.json');require(v['request_sha256']==sha(job/'request.json') and v['checked_rows']==len(req['eval_indices']) and abs(v['max_absolute_sum_error']-worst)<1e-12,'Invalid PMF audit record')
    return r,job

def fit(b,out,m,model,x,t,e):
    import numpy as np
    req=request(m,model);root=out/'jobs'/model['id'];root.mkdir(parents=True,exist_ok=True);done=root/'completed.json'
    if done.exists():verify_job(b,out,m,model,x,t,e);print('REUSE',model['id'],flush=True);return
    attempt='attempt_%03d'%(len(list(root.glob('attempt_*')))+1);job=root/attempt;job.mkdir();write(job/'request.json',req)
    inp,norm=arrays(req,x,t,e);np.savez_compressed(job/'input.npz',**inp)
    if norm is not None:np.savez(job/'normalizer.npz',**norm)
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['MPLBACKEND']='Agg'
    sig=signature(out,req);f=req['family'];name='tfm-final-'+sig[:16]
    if f=='deepsurv':
        cmd=['docker','run','--rm','--name',name,'-e','PYTHONDONTWRITEBYTECODE=1','-e','THEANO_FLAGS=device=cpu,floatX=float32','-v',str(ROOT/b.DS)+':/DeepSurv:ro','-v',str(PARENT/'legacy_deepsurv_worker.py')+':/worker.py:ro','-v',str(job)+':/job',m['environment']['image_id'],'python','-u','/worker.py','/job']
    elif f=='cox':cmd=[sys.executable,'-B','-u',str(PARENT/'fit_worker.py'),str(job)]
    else:cmd=[sys.executable,'-B','-u',str(HERE/'final.py'),'_worker',str(job)]
    print('FIT',model['id'],'steps',req['steps'],'train/predict',len(req['train_indices']),len(req['eval_indices']),flush=True);start=time.perf_counter()
    try:b.run_process(cmd,job/'training.log',env)
    except BaseException:
        if f=='deepsurv':
            import subprocess;subprocess.run(['docker','rm','-f',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        raise
    w=read(job/'worker_result.json');r=dict(signature=sig,attempt=attempt,id=model['id'],parameters=w['parameters'],best_step=w['best_step'],elapsed_s=w['elapsed_s'],wall_seconds=time.perf_counter()-start,artifacts={p.name:sha(p) for p in job.iterdir() if p.is_file()})
    write(done,r)
    try:verify_job(b,out,m,model,x,t,e)
    except BaseException:done.unlink();raise
    print('FITTED',model['id'],'no evaluation score calculated',flush=True)

def pair_matrices(t,e,*,risk=None,cif=None,first_event=None):
    import numpy as np
    pairs=(e[:,None]==1)&(t[:,None]<t[None,:]);wins=np.zeros(pairs.shape,dtype=bool);ties=wins.copy()
    for i in np.flatnonzero(e==1):
        j=np.flatnonzero(pairs[i]);a,b=(risk[i],risk[j]) if risk is not None else (cif[i,int(t[i])],cif[j,int(t[i])])
        if risk is not None and t[i]<first_event:ties[i,j]=True
        else:wins[i,j]=a>b;ties[i,j]=a==b
    return pairs,wins,ties

def bootstrap(pairs,win_mats,seed,reps):
    """Ordinary paired patient bootstrap, weighted comparable-pair U-statistic."""
    import numpy as np
    rng=np.random.default_rng(seed);n=len(pairs);w=rng.multinomial(n,np.full(n,1/n),size=reps).astype(np.float64)
    def quadratic(mat):
        mat=mat.astype(np.float64);return np.sum((w@mat)*w,axis=1)
    den=quadratic(pairs);ok=den>0;require(ok.sum()>=.99*reps,'Too many bootstrap samples with no comparable pairs')
    return {k:quadratic(v)[ok]/den[ok] for k,v in win_mats.items()},int(ok.sum())

def evaluate(b,out,m,x,t,e,verify=False):
    import numpy as np
    if not verify:require(not (out/'evaluation.json').exists(),'Evaluation already exists; use verify, not reevaluate')
    # Verify all 8 completed predictions before using any evaluation outcomes.
    jobs=[verify_job(b,out,m,model,x,t,e) for model in m['plan']['models']]
    tr,va=m['train_indices'],m['eval_indices'];tt,ee=t[va],e[va];rows=[];wins={};sens=[]
    for model,(r,job) in zip(m['plan']['models'],jobs):
        key=model['id'];f=model['family'];kw={};sec=None
        with np.load(job/'prediction.npz',allow_pickle=False) as z:
            if f in ('cox','deepsurv'):
                risk=z['risk_eval'];first=int(t[tr][e[tr]==1].min());kw=dict(risk=risk,ph_first_event=first);pairkw=dict(risk=risk,first_event=first)
                base=b.breslow(t[tr],e[tr],z['risk_train']);sec=lambda:b.secondary(t[tr],e[tr],tt,ee,lambda grid:b.ph_survival(base,risk,grid),risk=risk)
            else:
                p=z['pmf_eval'];cif=np.cumsum(p,axis=1);kw=pairkw=dict(cif=cif);sec=lambda:b.secondary(t[tr],e[tr],tt,ee,lambda grid:1-cif[:,grid],cif=cif)
                raw64=np.cumsum(p,axis=1,dtype=np.float64);norm64=raw64/raw64[:,-1,None];s0=b.strict_ctd(tt,ee,cif=cif)['ctd'];s1=b.strict_ctd(tt,ee,cif=raw64)['ctd'];s2=b.strict_ctd(tt,ee,cif=norm64)['ctd']
                sens.append(dict(model=key,ctd_raw32=s0,ctd_raw64=s1,ctd_normalized64=s2,delta_precision=s1-s0,delta_normalization=s2-s1,max_pmf_sum_error=check_pmf(p,(len(va),m['categories']))))
            scores=b.strict_ctd(tt,ee,**kw);pairs,w,ties=pair_matrices(tt,ee,**pairkw);require(int(pairs.sum())==scores['pairs'] and int(w.sum())==scores['concordant'] and int(ties.sum())==scores['prediction_ties'],'Pair implementation mismatch');wins[key]=w
            try:secondary=sec()
            except ValueError as ex:
                if str(ex)!='Survival outside [0,1]':raise
                secondary={'secondary_status':'raw survival outside phase-1 tolerance; not reported'}
            rows.append(dict(model=key,family=f,candidate=model['candidate'],steps=r['best_step'],parameters=r['parameters'],wall_seconds=r['wall_seconds'],**scores,**secondary))
    boot,n=bootstrap(pairs,wins,m['plan']['bootstrap_seed'],m['plan']['bootstrap_replicates'] if m['mode']!='smoke' else 100)
    def interval(v):return [float(q) for q in np.quantile(v,[.025,.975])]
    for row in rows:row['ctd_ci_low'],row['ctd_ci_high']=interval(boot[row['model']]);row['bootstrap_valid']=n
    main=m['plan']['primary_model'];ref=next(r for r in rows if r['model']==main);contrasts=[]
    for row in rows:
        key=row['model']
        if key==main:continue
        lo,hi=interval(boot[main]-boot[key]);contrasts.append(dict(reference=main,comparison=key,delta_ctd=ref['ctd']-row['ctd'],ci_low=lo,ci_high=hi,bootstrap_valid=n,role='primary' if key==m['plan']['primary_comparator'] else 'exploratory_unadjusted'))
    result=dict(mode=m['mode'],manifest_sha256=sha(out/'manifest.json'),n_eval=len(va),events=int(ee.sum()),n_train=len(tr),metrics=rows,contrasts=contrasts,pmf_sensitivity=sens,bootstrap_valid=n)
    if verify:
        require(read(out/'evaluation.json')==result,'Evaluation differs from stored results')
        for name,h in read(out/'evaluation_hashes.json').items():require(sha(out/name)==h,'Result file changed: '+name)
        print('VERIFIED all fitted models, inputs, prediction hashes and deterministic evaluation',flush=True)
    else:
        require(not (out/'evaluation.json').exists(),'Evaluation already exists; use verify, not reevaluate')
        b.atomic_csv(out/'holdout_scores_FINAL.csv',rows);b.atomic_csv(out/'holdout_paired_FINAL.csv',contrasts);b.atomic_csv(out/'pmf_sensitivity_FINAL.csv',sens);write(out/'evaluation.json',result)
        write(out/'evaluation_hashes.json',{k:sha(out/k) for k in ['evaluation.json','holdout_scores_FINAL.csv','holdout_paired_FINAL.csv','pmf_sensitivity_FINAL.csv']})
        print(json.dumps(result,indent=2),flush=True);print('SMOKE ONLY' if m['mode']=='smoke' else 'FINAL EVALUATION COMPLETE; no reselection',flush=True)

def selection_sensitivity(b,old):
    """Optional read-only sensitivity audit of the 480 prior validation predictions."""
    import numpy as np
    import pandas as pd
    stage=STAGE2/'outputs'/'kan1l_selection_v1';d=pd.read_csv(stage/'all_completed.csv');rows=[]
    require(len(d)==480 and not d.duplicated(['candidate','outer','inner']).any(),'Incomplete selection scores')
    _,t,e,_=b.load_data();hold=set(old['splits']['reserved_holdout'])
    for r in d.itertuples(index=False):
        path=ROOT/r.job_path;require(path.is_relative_to(ROOT) and path.name=='completed.json','Unexpected job path')
        rec=read(path);b.verify_done(path,rec['signature']);job=path.parent/rec['attempt'];req=read(job/'request.json')
        sp=old['splits']['outer'][r.outer]['inner'][r.inner];va=sp['valid'];require(req['mode']=='inner' and req['eval_indices']==va and req['train_indices']==sp['train'] and not set(va)&hold,'Wrong validation data')
        with np.load(job/'prediction.npz',allow_pickle=False) as z:
            p=z['pmf_eval'];err=check_pmf(p,(len(va),old['categories']));v=b.strict_ctd(t[va],e[va],cif=np.cumsum(p,axis=1))['ctd'];require(abs(v-r.ctd)<1e-12,'Original score differs')
            c=np.cumsum(p,axis=1,dtype=np.float64);raw=b.strict_ctd(t[va],e[va],cif=c)['ctd'];norm=b.strict_ctd(t[va],e[va],cif=c/c[:,-1,None])['ctd']
        rows.append(dict(candidate=int(r.candidate),outer=int(r.outer),inner=int(r.inner),raw32=v,raw64=raw,normalized64=norm,delta_precision=raw-v,delta_normalization=norm-raw,max_pmf_sum_error=err))
        if len(rows)%30==0:print('SENSITIVITY',len(rows),'/480',flush=True)
    out=HERE/'outputs'/'selection_sensitivity_v1';out.mkdir(parents=True,exist_ok=True);b.atomic_csv(out/'selection_pmf_sensitivity.csv',rows)
    q=pd.DataFrame(rows).groupby('candidate')[['raw32','raw64','normalized64','delta_precision','delta_normalization']].mean();q.to_csv(out/'selection_pmf_summary.csv');print(q.to_string(),flush=True)
    print('SELECTION SENSITIVITY COMPLETE; no reselection and no holdout outcomes used',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','smoke','fit','evaluate','verify','status','sensitivity']);a=p.parse_args()
    if a.action=='status':
        if not (OUT/'manifest.json').exists():print('NOT PREPARED');return
        m=read(OUT/'manifest.json');n=sum((OUT/'jobs'/q['id']/'completed.json').exists() for q in m['plan']['models']);print(f'Fitted records {n}/8 (not integrity check); evaluation: {(OUT/"evaluation.json").exists()}');return
    if a.action=='sensitivity':
        with lock(HERE/'outputs'/'selection_sensitivity_v1'):
            b,old,plan,x,t,e=load();selection_sensitivity(b,old)
        return
    out=SMOKE if a.action=='smoke' else OUT
    with lock(out):
        b,old,plan,x,t,e=load();m=get_manifest(out,old,plan,a.action=='smoke',create=a.action in ('prepare','smoke'))
        if a.action=='prepare':print('PREPARED; models, steps, seed, metrics and holdout frozen; no fitting or evaluation');return
        if a.action in ('smoke','fit'):
            import subprocess
            image=subprocess.check_output(['docker','image','inspect',b.IMAGE,'--format','{{.Id}}'],text=True).strip();require(image==old['environment']['image_id'],'Historical Docker image differs')
            if a.action=='fit':
                require((SMOKE/'evaluation.json').exists(),'Run smoke successfully first')
                sm=get_manifest(SMOKE,old,plan,True);require(read(SMOKE/'evaluation.json')['manifest_sha256']==sha(SMOKE/'manifest.json'),'Smoke evaluation mismatch')
            for model in plan['models']:fit(b,out,m,model,x,t,e)
            print('8/8 FITTED; no holdout metric computed',flush=True)
            if a.action=='smoke':evaluate(b,out,m,x,t,e,verify=(out/'evaluation.json').exists());print('SMOKE PASSED',flush=True)
        else:evaluate(b,out,m,x,t,e,verify=a.action=='verify')

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='_worker':pmf_worker(sys.argv[2])
    else:main()
