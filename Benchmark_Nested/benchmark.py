"""METABRIC benchmark, fixed 5x3 nested CV, reserved holdout. New files only."""
import argparse,csv,hashlib,importlib.metadata,json,os,platform,random,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold,train_test_split
from metrics import strict_ctd,secondary,breslow,ph_survival
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
BASE='da8f722e5fa5635d38f942385e8e866a898aae0b'
KAN='DeepHit-KAN/DeepHit'; MLP='DeepHit-MLP/DeepHit_ctd'; DS='DeepSurv'
FAMILIES=['cox','deepsurv','mlp','kan1l','kanmulti']
CATEGORIES=11061  # Frozen historical output size: int(9218*1.2), not recalculated per fold.
DATA=KAN+'/sample data/METABRIC/'
SEED=20261206; OUTER_SEED=20261207; PANEL_SEED=20261208
IMAGE='deepsurv-metabric'; N_OUT=5; N_IN=3; N_CAND=8


def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()


def atomic_json(p,o):
    p=Path(p); q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(o,indent=2,sort_keys=True,allow_nan=False),encoding='utf-8');os.replace(q,p)


def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def atomic_csv(p,rows):
    if not rows:return
    p=Path(p);q=p.with_suffix('.tmp'); fields=list(dict.fromkeys(k for r in rows for k in r))
    with q.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    os.replace(q,p)


def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()


def fingerprints():
    # Verify original source bytes against the frozen Git commit (not the whole working tree).
    rel=[KAN+'/'+n for n in ['class_DeepHit.py','get_main_CTD_1L.py','get_main_CTD_MULTI.py','import_data.py','utils_eval_CTD.py','MultKAN.py','KANLayer.py','Symbolic_KANLayer.py','LBFGS.py','spline.py','utils.py','hypothesis.py','main_RandomSearch_CTD_1L.py','main_RandomSearch_CTD_MULTI.py']]
    rel += [MLP+'/'+n for n in ['class_DeepHit_MLP_FINAL.py','get_main_MLP_FINAL.py','import_data_MLP_FINAL.py','utils_eval_MLP_FINAL.py','main_RandomSearch_MLP_FINAL.py']]
    rel += [DS+'/experiments/scripts/'+n for n in ['cph_common.py','deepsurv_common.py','prepare_common_metabric.py']]
    rel += [DS+'/experiments/deepsurv/Dockerfile.metabric']
    rel += sorted(str(p.relative_to(ROOT)).replace('\\','/') for p in (ROOT/DS/'deepsurv').rglob('*.py'))
    rel += [d+'/sample data/METABRIC/'+n for d in [KAN,MLP] for n in ['cleaned_features_final.csv','label.csv']]
    out={}
    for p in rel:
        path=ROOT/p
        if not path.is_file():raise RuntimeError('Missing source: '+p)
        expected=git('rev-parse',BASE+':'+p)
        actual=git('hash-object',str(path)) # Git filters normalize CRLF as configured.
        if expected!=actual:
            # Windows checkout may convert LF to CRLF. Compare raw normalized bytes too.
            b=path.read_bytes().replace(b'\r\n',b'\n'); blob=hashlib.sha1(('blob %d\0'%len(b)).encode()+b).hexdigest()
            if blob!=expected:raise RuntimeError('Source differs from frozen commit: '+p+'. No files modified; inspect before running.')
        out[p]=sha(path)
    out.update({'Benchmark_Nested/'+p.name:sha(p) for p in HERE.glob('*.py') if not p.name.startswith('test_')})
    return out


def load_data():
    df=pd.read_csv(ROOT/DATA/'cleaned_features_final.csv'); lab=pd.read_csv(ROOT/DATA/'label.csv')
    x=df.to_numpy(dtype=np.float64); t=lab['event_time'].to_numpy(dtype=np.float64); e=lab['label'].to_numpy(dtype=np.float64)
    if x.shape[1]!=79 or len(x)!=len(t) or not np.isfinite(x).all() or not np.isfinite(t).all() or not np.isfinite(e).all():raise ValueError('Invalid METABRIC data')
    if not np.all(t==np.floor(t)) or t.min()<0 or t.max()>=CATEGORIES-1 or set(e)!={0.,1.}:raise ValueError('Unexpected label/time support; do not silently discretize or truncate')
    for n in ['cleaned_features_final.csv','label.csv']:
        a=(ROOT/DATA/n).read_bytes().replace(b'\r\n',b'\n');b=(ROOT/MLP/'sample data/METABRIC'/n).read_bytes().replace(b'\r\n',b'\n');
        if a!=b:raise RuntimeError('MLP and KAN datasets differ')
    return x,t.astype(np.int64),e.astype(np.int32),list(df.columns)


def splits(e):
    idx=np.arange(len(e)); dev,hold=train_test_split(idx,test_size=.2,random_state=SEED,stratify=e); dev=np.sort(dev);hold=np.sort(hold)
    outs=[]
    for o,(a,b) in enumerate(StratifiedKFold(N_OUT,shuffle=True,random_state=OUTER_SEED).split(dev,e[dev])):
        tr,te=dev[a],dev[b]; inn=[]
        for i,(c,d) in enumerate(StratifiedKFold(N_IN,shuffle=True,random_state=OUTER_SEED+100+o).split(tr,e[tr])):
            inn.append({'train':tr[c].tolist(),'valid':tr[d].tolist(),'seed':7001+100*o+i})
        outs.append({'outer':o,'development':tr.tolist(),'test':te.tolist(),'inner':inn,'refit_seed':9001+o})
    alltest=np.concatenate([a['test'] for a in outs]); assert np.array_equal(np.sort(alltest),dev)
    assert not np.intersect1d(dev,hold).size
    for a in outs:
        d=np.asarray(a['development']);te=np.asarray(a['test']);assert not np.intersect1d(d,te).size and np.array_equal(np.sort(np.r_[d,te]),dev)
        assert np.array_equal(np.sort(np.concatenate([f['valid'] for f in a['inner']])),np.sort(d))
        for f in a['inner']:
            assert not np.intersect1d(f['train'],f['valid']).size and np.array_equal(np.sort(np.r_[f['train'],f['valid']]),np.sort(d))
            for k in ['train','valid']:assert len(np.unique(e[f[k]]))==2
    return {'development':dev.tolist(),'reserved_holdout':hold.tolist(),'outer':outs}


def unique_draw(n,fn,rng):
    result=[];keys=set()
    while len(result)<n:
        hp=fn(rng); k=json.dumps(hp,sort_keys=True)
        if k not in keys: keys.add(k);result.append(hp)
    return result


def panels():
    # Same historical search spaces; fixed panel across outer folds. Match KAN
    # non-depth hyperparameters to isolate the effect of depth at equal budget.
    base=dict(mb_size=32,iteration=8000,lr_train=1e-4,keep_prob=.6,alpha=1.,beta=1.,gamma=0.)
    def kan(r):
        return dict(base,num_layers_shared=1,num_layers_CS=1,sum_nodes_shared=r.choice([8,16,32,64]),mult_nodes_shared=r.choice([0,4,8]),sum_nodes_CS=r.choice([8,16,32,64]),mult_nodes_CS=r.choice([0,4,8]),grid=r.choice([5,10,15,20,30]),k=r.choice([1,3]),grid_eps=r.choice([0.,.02,.1,.5,1.]),noise_scale=r.choice([.1,.3,.5]),grid_range=r.choice([[-1,1],[-2,2],[-3,3]]),sparse_init=r.choice([False,True]),mult_arity=2)
    def mlp(r):return dict(base,h_dim_shared=r.choice([50,100,200,300]),num_layers_shared=r.choice([1,2,3,5]),h_dim_CS=r.choice([50,100,200,300]),num_layers_CS=r.choice([1,2,3,5]),active_fn=r.choice(['relu','elu','tanh']))
    k=unique_draw(N_CAND,kan,random.Random(PANEL_SEED));r=random.Random(PANEL_SEED+1)
    multi=[dict(h,num_layers_shared=r.choice([3,5]),num_layers_CS=r.choice([3,5])) for h in k]
    # Historical DeepSurv baseline included exactly; seven predeclared variations.
    ds=dict(n_in=79,learning_rate=.0020065103592061526,dropout=.034404296875000004,lr_decay=.00055220703125,momentum=.8109013671875,L2_reg=4.6593974609375,batch_norm=False,standardize=False,hidden_layers_sizes=[42,42,42],activation='selu')
    dr=random.Random(PANEL_SEED+3)
    def ds_draw(r):return dict(ds,learning_rate=r.choice([.0005,.001,.002,.003]),dropout=r.choice([0.,.1,.3]),L2_reg=r.choice([.01,.1,1.,4.6593974609375]),hidden_layers_sizes=r.choice([[32],[64],[32,32],[64,64],[42,42,42]]),activation=r.choice(['rectify','selu']))
    return {'cox':[{}],'deepsurv':[ds]+unique_draw(N_CAND-1,ds_draw,dr),'mlp':unique_draw(N_CAND,mlp,random.Random(PANEL_SEED+2)),'kan1l':k,'kanmulti':multi}


def environment():
    vs={}
    for p in ['numpy','pandas','scipy','scikit-learn','torch','lifelines','matplotlib','sympy','PyYAML','tqdm','h5py']:
        try:vs[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:raise RuntimeError('Missing package '+p+'; see requirements-modern.txt')
    image_id=subprocess.check_output(['docker','image','inspect',IMAGE,'--format','{{.Id}}'],text=True).strip()
    if not image_id:raise RuntimeError('DeepSurv image missing')
    return {'python':sys.version,'platform':platform.platform(),'packages':vs,'deepsurv_image':IMAGE,'image_id':image_id}


def manifest(args,x,e,features):
    return {'version':1,'mode':'smoke' if args.action=='smoke' else 'full','base_commit':BASE,'sources':fingerprints(),'environment':environment(),'n':len(x),'features':features,'categories':CATEGORIES,'threads':args.threads,'predict_batch':args.predict_batch,'splits':splits(e),'panels':panels(),'primary':'strict historical Antolini-style Ctd, same pairs for all, ties zero; PH uses log-risk ordering after first training event, ties before; half-ties also stored','reserved_holdout':'No fitting/evaluation on reserved 20%; historically explored cohort, not external','refit':'median inner best step, fresh model on outer development; original KAN grid schedule','secondary':'IPCW fixed risk at training Q80 truncated by G>0.1; IBS Q10 to same tau','search':'8 fixed candidates per neural family, matched KAN non-depth hp; Cox unpenalized','deepsurv':'original Theano/Lasagne model and optimizer; common validation Ctd; historical effective constant lr; original sorted-risk-set loss retained'}


def run_process(cmd,log,env=None):
    with open(log,'w',encoding='utf-8') as f:
        p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env)
        try:
            for line in p.stdout:
                f.write(line);f.flush();print(line,end='',flush=True)
            if p.wait()!=0:raise RuntimeError('Worker failed; see '+str(log))
        except BaseException:
            if p.poll() is None:p.terminate();p.wait()
            raise


def verify_done(path,signature):
    if not path.exists():return None
    r=read_json(path)
    if r['signature']!=signature:raise RuntimeError('Existing completed job signature mismatch: '+str(path))
    for name,h in r['artifacts'].items():
        p=path.parent/r['attempt']/name
        if not p.is_file() or sha(p)!=h:raise RuntimeError('Artifact verification failed: '+str(p))
    return r


def execute(out,man,family,o,c,i,mode,tr,va,seed,hp,steps,x,t,e,smoke):
    tag='inner_%d'%i if mode=='inner' else 'outer_refit'; key=f'{family}/outer_{o}/candidate_{c:02d}/{tag}'
    root=out/'jobs'/key;root.mkdir(parents=True,exist_ok=True)
    val_every=(2 if smoke else (100 if family=='deepsurv' else 200))
    req={'family':family,'mode':mode,'outer':o,'candidate':c,'inner':i,'seed':seed,'hp':hp,'steps':steps,'validation_every':val_every,'categories':CATEGORIES,'threads':man['threads'],'predict_batch':man['predict_batch'],'train_indices':list(map(int,tr)),'eval_indices':list(map(int,va))}
    signature=hashlib.sha256((sha(out/'manifest.json')+json.dumps(req,sort_keys=True)).encode()).hexdigest()
    done=root/'completed.json'; old=verify_done(done,signature)
    if old:print('REUSE',key,flush=True);return old
    attempt='attempt_%03d'%(len(list(root.glob('attempt_*')))+1);job=root/attempt;job.mkdir()
    atomic_json(job/'request.json',req)
    inp={'x_train':x[tr],'x_eval':x[va],'t_train':t[tr],'e_train':e[tr]}
    if mode=='inner':inp.update(t_eval=t[va],e_eval=e[va])
    if family=='deepsurv':
        mu=inp['x_train'].mean(axis=0);sd=inp['x_train'].std(axis=0);sd[sd==0]=1
        inp['x_train']=((inp['x_train']-mu)/sd).astype(np.float32);inp['x_eval']=((inp['x_eval']-mu)/sd).astype(np.float32)
        np.savez(job/'normalizer.npz',offset=mu,scale=sd)
    np.savez_compressed(job/'input.npz',**inp)
    print('\nFIT',key,'steps',steps,'train/eval',len(tr),len(va),flush=True)
    env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1';env['MPLBACKEND']='Agg'
    if family=='deepsurv':
        # Mount original model read-only; only isolated job can be written.
        cmd=['docker','run','--rm','--name','tfm-nested-'+signature[:16],'-e','PYTHONDONTWRITEBYTECODE=1','-e','THEANO_FLAGS=device=cpu,floatX=float32','-v',str(ROOT/DS)+':/DeepSurv:ro','-v',str(HERE/'legacy_deepsurv_worker.py')+':/worker.py:ro','-v',str(job)+':/job',man['environment']['image_id'],'python','-u','/worker.py','/job']
    else:cmd=[sys.executable,'-B','-u',str(HERE/'fit_worker.py'),str(job)]
    start=time.perf_counter()
    try:
        run_process(cmd,job/'training.log',env)
    except BaseException:
        if family=='deepsurv':
            subprocess.run(['docker','rm','-f','tfm-nested-'+signature[:16]],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        raise
    wall_seconds=time.perf_counter()-start;worker=read_json(job/'worker_result.json')
    with np.load(job/'prediction.npz',allow_pickle=False) as pred:
        if family in ('cox','deepsurv'):
            risk=np.asarray(pred['risk_eval']).reshape(-1);rtrain=np.asarray(pred['risk_train']).reshape(-1)
            scores=strict_ctd(t[va],e[va],risk=risk,ph_first_event=int(t[tr][e[tr]==1].min()))
            if mode!='inner':
                baseline=breslow(t[tr],e[tr],rtrain);np.savez(job/'breslow_baseline.npz',times=baseline[0],cumhaz=baseline[1],center=baseline[2]);scores.update(secondary(t[tr],e[tr],t[va],e[va],lambda grid:ph_survival(baseline,risk,grid),risk=risk))
        else:
            p=pred['pmf_eval'];cif=np.cumsum(p,axis=1);scores=strict_ctd(t[va],e[va],cif=cif)
            if mode!='inner':scores.update(secondary(t[tr],e[tr],t[va],e[va],lambda grid:1-cif[:,grid],cif=cif))
    if mode=='inner' and abs(scores['ctd']-worker['best_valid'])>1e-9:raise RuntimeError('Restored checkpoint score mismatch')
    files=[p for p in job.iterdir() if p.is_file()]
    r={'signature':signature,'attempt':attempt,'family':family,'outer':o,'candidate':c,'inner':i,'mode':mode,'seed':seed,'best_step':worker['best_step'],'parameters':worker['parameters'],'elapsed_s':worker['elapsed_s'],'wall_seconds':wall_seconds,**scores,'artifacts':{p.name:sha(p) for p in files}}
    atomic_json(done,r);print('DONE',key,'Ctd',scores['ctd'],flush=True);return r


def summary(out,man,smoke):
    rows=[]
    for p in sorted((out/'jobs').rglob('completed.json')) if (out/'jobs').exists() else []:
        r=read_json(p);rows.append({k:v for k,v in r.items() if k not in ['artifacts','signature','attempt']})
    atomic_csv(out/'all_completed.csv',rows)
    finals=[r for r in rows if r['mode']=='refit'];atomic_csv(out/'outer_scores_partial.csv',finals)
    if smoke or len(finals)!=N_OUT*len(FAMILIES):return
    for p in (out/'jobs').rglob('completed.json'):
        r=read_json(p)
        if r['mode']=='refit':verify_done(p,r['signature'])
    for f in FAMILIES:
        if sorted(r['outer'] for r in finals if r['family']==f)!=list(range(N_OUT)):raise RuntimeError('Missing/duplicate outer results')
    table=[]
    for f in FAMILIES:
        rr=[r for r in finals if r['family']==f]; vals=[r['ctd'] for r in rr]; a={'family':f,'n_outer':len(vals),'mean_ctd':statistics.mean(vals),'sd_ctd_sample':statistics.stdev(vals),'median_ctd':statistics.median(vals),'min_ctd':min(vals),'max_ctd':max(vals)}
        for metric in ['ctd_half_ties','ipcw_c_tau','ibs','parameters','elapsed_s','wall_seconds']:
            vv=[r[metric] for r in rr if r.get(metric) is not None];a[metric+'_mean']=statistics.mean(vv) if vv else None;a[metric+'_n']=len(vv)
        table.append(a)
    table.sort(key=lambda r:-r['mean_ctd']);atomic_csv(out/'model_summary_FINAL.csv',table);atomic_csv(out/'outer_scores_FINAL.csv',finals)
    print(pd.DataFrame(table).to_string(index=False),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['prepare','smoke','run','status']);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--predict-batch',type=int,default=32);ap.add_argument('--family',choices=FAMILIES);ap.add_argument('--outer',type=int,choices=range(N_OUT));ap.add_argument('--max-new-jobs',type=int);args=ap.parse_args()
    if args.threads<1 or args.predict_batch<1 or (args.max_new_jobs is not None and args.max_new_jobs<1):ap.error('positive limits required')
    smoke=args.action=='smoke'
    if smoke and args.outer not in (None,0):ap.error('smoke uses outer 0 only')
    out=HERE/'outputs'/('smoke_v1' if smoke else 'nested_v1');out.mkdir(parents=True,exist_ok=True)
    if args.action=='status':
        if not (out/'manifest.json').exists():print('Not prepared');return
        rows=[read_json(p) for p in (out/'jobs').rglob('completed.json')];print('Completed',len(rows),'/ 505');
        for f in FAMILIES:print(f,sum(r['family']==f for r in rows),'/',5 if f=='cox' else 125)
        return
    lock=out/'RUNNING.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('Run lock exists; check no active process/container before deleting: '+str(lock))
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        x,t,e,features=load_data();man=manifest(args,x,e,features);mp=out/'manifest.json'
        if mp.exists():
            if read_json(mp)!=man:raise RuntimeError('Manifest differs. Preserve old directory; do not mix runs.')
        else:atomic_json(mp,man)
        atomic_json(out/'splits.json',man['splits']);atomic_json(out/'candidate_panels.json',man['panels'])
        print('Patients',len(x),'events',int(e.sum()),'dev/holdout',len(man['splits']['development']),len(man['splits']['reserved_holdout']),flush=True)
        for a in man['splits']['outer']:print('outer',a['outer'],'dev',len(a['development']),'test',len(a['test']),'inner sizes',[(len(f['train']),len(f['valid'])) for f in a['inner']],flush=True)
        if args.action=='prepare':print('PREPARED; no training');return
        new=0
        def fit(*args2):
            nonlocal new
            family,o,c,i,mode=args2[:5]; tag='inner_%d'%i if mode=='inner' else 'outer_refit';p=out/'jobs'/f'{family}/outer_{o}/candidate_{c:02d}/{tag}/completed.json'
            existed=p.exists();r=execute(out,man,*args2,x,t,e,smoke)
            if not existed:new+=1
            summary(out,man,smoke)
            return r
        for a in man['splits']['outer'][:1 if smoke else N_OUT]:
            o=a['outer']
            if args.outer is not None and o!=args.outer:continue
            for f in FAMILIES:
                if args.family and f!=args.family:continue
                if f=='cox':
                    fit(f,o,0,None,'refit',a['development'],a['test'],a['refit_seed'],{},0)
                else:
                    candidates=[]
                    for c,hp in enumerate(man['panels'][f][:1 if smoke else N_CAND]):
                        rr=[]
                        for i,sp in enumerate(a['inner'][:1 if smoke else N_IN]):
                            rr.append(fit(f,o,c,i,'inner',sp['train'],sp['valid'],sp['seed'],hp,2 if smoke else (500 if f=='deepsurv' else 8000)))
                            if args.max_new_jobs and new>=args.max_new_jobs:print('Job limit reached');return
                        vals=[r['ctd'] for r in rr];candidates.append({'candidate':c,'mean_ctd':statistics.mean(vals),'sd_ctd':statistics.stdev(vals) if len(vals)>1 else 0.,'refit_steps':int(statistics.median(r['best_step'] for r in rr)),'hp':hp})
                    candidates.sort(key=lambda a:(-a['mean_ctd'],a['sd_ctd'],a['candidate']));best=candidates[0]
                    selection=out/'jobs'/f/f'outer_{o}'/'selection.json';atomic_json(selection,{'ranking':candidates,'winner':best,'smoke':smoke})
                    fit(f,o,best['candidate'],None,'refit',a['development'],a['test'],a['refit_seed'],best['hp'],best['refit_steps'])
                if args.max_new_jobs and new>=args.max_new_jobs:print('Job limit reached');return
        summary(out,man,smoke);print('SMOKE ONLY; not scientific results' if smoke else 'Requested jobs finished; FINAL table only when all 505 jobs complete',flush=True)
    finally:lock.unlink(missing_ok=True)
if __name__=='__main__':main()
