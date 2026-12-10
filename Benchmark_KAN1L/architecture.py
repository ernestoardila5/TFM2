"""Phase 2: fixed-panel KAN1L architecture selection on phase-1 inner folds only.
Uses Benchmark_Nested's ORIGINAL worker, metric and executor without modification.
Never trains or evaluates on reserved holdout; no outer refits in this phase.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT = ROOT / 'Benchmark_Nested'
OLD = PARENT / 'outputs' / 'nested_v1'
OUT = HERE / 'outputs' / 'kan1l_selection_v1'
SMOKE = HERE / 'outputs' / 'smoke_v1'
PARENT_MANIFEST_SHA = '947c5fea6cb78fc2ab8fa8b270eb0d560fd403efb12824bc087f9b2b4ccdd56d'
PARENT_CSV_SHA = '941ba7462ae52fcb98b0550926180a413984e04d59b3fedeae4f2a024122de40'
BASE = 'da8f722e5fa5635d38f942385e8e866a898aae0b'
N_OLD, N_CAND, N_OUT, N_IN = 8, 32, 5, 3
TOTAL, REUSED, NEW = N_CAND*N_OUT*N_IN, N_OLD*N_OUT*N_IN, (N_CAND-N_OLD)*N_OUT*N_IN
# Exact five original winner JSONs from the frozen GitHub commit; out_path excluded.
# Historical winner IDs from compare_KAN1L_architectures.py, one-based RS.
HIST = [
    (0,4,8,4,16,8,20,3,.02,.1,[-1,1],True),
    (1,7,64,0,32,4,10,3,.02,.3,[-2,2],False),
    (2,7,64,0,32,0,15,3,0.,.5,[-3,3],False),
    (3,8,8,8,64,0,5,1,.02,.5,[-2,2],False),
    (4,1,32,0,16,8,15,1,0.,.1,[-3,3],True),
]
FIXED = dict(mb_size=32,iteration=8000,lr_train=1e-4,keep_prob=.6,
             alpha=1.,beta=1.,gamma=0.,num_layers_shared=1,num_layers_CS=1,mult_arity=2)
REQUIRED_ARTIFACTS = {'request.json','input.npz','normalizer.npz','weights.pt',
                      'prediction.npz','worker_result.json','training.log'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, obj):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_csv(path, rows):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def canonical(hp):
    # Python int and float representations for original numeric fields normalized.
    return json.dumps(dict(hp, alpha=float(hp['alpha']), beta=float(hp['beta']),
                           gamma=float(hp['gamma']),grid_eps=float(hp['grid_eps'])), sort_keys=True)


def validate_hp(hp):
    require(all(hp.get(k) == v for k,v in FIXED.items()), 'Changed fixed training/1L setting')
    require(set(hp) == set(FIXED) | {'sum_nodes_shared','mult_nodes_shared','sum_nodes_CS',
        'mult_nodes_CS','grid','k','grid_eps','noise_scale','grid_range','sparse_init'}, 'Unexpected hp keys')
    for key in ('sum_nodes_shared','sum_nodes_CS'):
        require(hp[key] in [8,16,32,64], 'Width outside original search space')
    for key in ('mult_nodes_shared','mult_nodes_CS'):
        require(hp[key] in [0,4,8], 'Multiplication count outside search space')
    require(hp['grid'] in [5,10,15,20,30] and hp['k'] in [1,3], 'Unexpected spline settings')
    require(hp['grid_eps'] in [0.,.02,.1,.5,1.] and hp['noise_scale'] in [.1,.3,.5], 'Unexpected grid/noise setting')
    require(hp['grid_range'] in [[-1,1],[-2,2],[-3,3]] and type(hp['sparse_init']) is bool, 'Unexpected initialization')


def build_panel(old_panel):
    require(len(old_panel)==8, 'Expected eight original candidates')
    rows = []; pairs = []
    def add(hp, origin, parent=None, history=None):
        validate_hp(hp)
        cid = len(rows)
        require(canonical(hp) not in [canonical(r['hp']) for r in rows], 'Duplicate architecture '+str(cid))
        rows.append(dict(candidate=cid, origin=origin, parent=parent, historical_source=history, hp=dict(hp)))
        return cid
    for hp in old_panel:
        add(hp, 'nested_v1_reuse')
    for i in range(8):
        hp=rows[i]['hp']; j=add(dict(hp,k=4-hp['k']), 'matched_spline_order', i)
        pairs.append(dict(a=i,b=j,kind='spline_order',changed='k'))
    historical_ids=[]
    for o,rs,ss,ms,sc,mc,g,k,eps,noise,gr,sparse in HIST:
        hp=dict(FIXED,sum_nodes_shared=ss,mult_nodes_shared=ms,sum_nodes_CS=sc,mult_nodes_CS=mc,
                grid=g,k=k,grid_eps=eps,noise_scale=noise,grid_range=gr,sparse_init=sparse)
        historical_ids.append(add(hp,'historical_winner',history=f'O{o}_RS{rs:02d}'))
    for i in historical_ids:
        hp=rows[i]['hp']; j=add(dict(hp,k=4-hp['k']), 'matched_spline_order', i)
        pairs.append(dict(a=i,b=j,kind='spline_order',changed='k'))
    # Predeclared targeted extensions of phase-1 inner winners 2,4,6.
    # Exactly one hyperparameter changes. Multiplication count changes total width too;
    # do not interpret this as an isolated effect at equal width/parameter count.
    for i,width in [(2,32),(4,16),(6,32)]:
        hp=rows[i]['hp']; j=add(dict(hp,sum_nodes_shared=width),'matched_shared_width',i)
        pairs.append(dict(a=i,b=j,kind='shared_width',changed='sum_nodes_shared'))
        j=add(dict(hp,mult_nodes_shared=0 if hp['mult_nodes_shared'] else 4),'matched_shared_mult',i)
        pairs.append(dict(a=i,b=j,kind='shared_mult',changed='mult_nodes_shared'))
    require(len(rows)==N_CAND and len(pairs)==19, 'Unexpected panel size')
    for p in pairs:
        a,b=rows[p['a']]['hp'],rows[p['b']]['hp']
        require([k for k in a if a[k]!=b[k]]==[p['changed']], 'Pair is not one-factor matched')
    return rows,pairs


def check_splits(s,n):
    def ids(values):
        result=set(values)
        require(len(result)==len(values) and all(type(i) is int and 0<=i<n for i in values),'Invalid or duplicate index')
        return result
    dev,hold=ids(s['development']),ids(s['reserved_holdout'])
    require(len(dev)==1584 and len(hold)==397 and not dev&hold and dev|hold==set(range(n)), 'Invalid reserved split')
    require(len(s['outer'])==5,'Expected five outer folds'); tests=[]
    for o,a in enumerate(s['outer']):
        require(a['outer']==o,'Unexpected outer index')
        d,te=ids(a['development']),ids(a['test']); tests.extend(a['test'])
        require(not d&te and d|te==dev and not (d|te)&hold,'Invalid outer split')
        require(len(a['inner'])==3,'Expected three inner folds'); validations=[]
        for i,f in enumerate(a['inner']):
            tr,va=ids(f['train']),ids(f['valid']);validations.extend(f['valid'])
            require(not tr&va and tr|va==d and not (tr|va)&(te|hold),'Invalid inner split')
            require(f['seed']==7001+100*o+i,'Changed seed')
        require(len(validations)==len(d) and set(validations)==d,'Invalid inner coverage')
    require(len(tests)==len(dev) and set(tests)==dev,'Invalid outer coverage')
    return dev,hold


def request(man,row,o,i,smoke=False):
    sp=man['splits']['outer'][o]['inner'][i]
    return dict(family='kan1l',mode='inner',outer=o,candidate=row['candidate'],inner=i,
                seed=sp['seed'],hp=row['hp'],steps=2 if smoke else 8000,
                validation_every=2 if smoke else 200,categories=man['categories'],
                threads=man['threads'],predict_batch=man['predict_batch'],
                train_indices=sp['train'],eval_indices=sp['valid'])


def job_path(out,c,o,i):
    return out/'jobs'/'kan1l'/f'outer_{o}'/f'candidate_{c:02d}'/f'inner_{i}'/'completed.json'


def signature(manifest_sha,req):
    return hashlib.sha256((manifest_sha+json.dumps(req,sort_keys=True)).encode()).hexdigest()


def validate_record(r,req):
    for k in ['family','mode','outer','candidate','inner','seed']:
        require(r.get(k)==req[k], 'Completed record differs in '+k)
    require(0<=r['ctd']<=1 and math.isfinite(r['ctd']), 'Invalid Ctd')
    require(r['pairs']>0 and 0<=r['concordant']<=r['pairs'] and 0<=r['prediction_ties']<=r['pairs']-r['concordant'], 'Invalid pair counts')
    require(abs(r['ctd']-r['concordant']/r['pairs'])<1e-12,'Invalid Ctd counts')
    require(abs(r['ctd_half_ties']-(r['concordant']+.5*r['prediction_ties'])/r['pairs'])<1e-12,'Invalid half-tie Ctd')
    require(0<r['best_step']<=req['steps'] and r['best_step']%req['validation_every']==0,'Invalid best step')
    require(r['parameters']>0 and math.isfinite(r['elapsed_s']) and r['elapsed_s']>=0,'Invalid parameters/time')
    require(REQUIRED_ARTIFACTS<=set(r['artifacts']), 'Missing checkpoint artifacts')
    require(r['attempt'].startswith('attempt_') and r['attempt'][8:].isdigit(),'Unsafe attempt name')
    require(all(Path(k).name==k and k not in ('.','..') for k in r['artifacts']),'Unsafe artifact name')


def verify_job(b,path,msha,req,x,t,e,deep=False):
    require(path.is_file(),'Missing completed job: '+str(path))
    r=read_json(path);validate_record(r,req)
    b.verify_done(path,signature(msha,req)) # verifies bytes of ALL original job artifacts
    attempt=path.parent/r['attempt']
    require(read_json(attempt/'request.json')==req,'Stored request differs: '+str(path))
    w=read_json(attempt/'worker_result.json'); hist=w['history']
    require(hist and all(math.isfinite(z['loss']) and math.isfinite(z['valid_ctd']) for z in hist),'Invalid history')
    best=max(hist,key=lambda z:z['valid_ctd']) # first maximum as in worker
    require(best['step']==r['best_step'] and w['best_step']==r['best_step'] and w['parameters']==r['parameters'], 'Invalid best checkpoint record')
    require(abs(best['valid_ctd']-r['ctd'])<1e-9 and abs(w['best_valid']-r['ctd'])<1e-9,'Checkpoint Ctd mismatch')
    if deep:
        import numpy as np
        tr,va=req['train_indices'],req['eval_indices']
        with np.load(attempt/'input.npz',allow_pickle=False) as z:
            require(set(z.files)=={'x_train','x_eval','t_train','e_train','t_eval','e_eval'},'Unexpected input fields')
            for k,expected in [('x_train',x[tr]),('x_eval',x[va]),('t_train',t[tr]),('e_train',e[tr]),('t_eval',t[va]),('e_eval',e[va])]:
                require(np.array_equal(z[k],expected),'Input mismatch '+k+' '+str(path))
        with np.load(attempt/'normalizer.npz',allow_pickle=False) as z:
            mu=x[tr].mean(axis=0,dtype=np.float64);sd=x[tr].std(axis=0,dtype=np.float64);sd[sd==0]=1
            require(str(z['mode'])=='standard' and np.array_equal(z['offset'],mu) and np.array_equal(z['scale'],sd),'Normalizer mismatch '+str(path))
        with np.load(attempt/'prediction.npz',allow_pickle=False) as z:
            p=z['pmf_eval'];require(p.shape==(len(va),req['categories']) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(axis=1),1,atol=2e-5),'Invalid PMF')
            c=b.strict_ctd(t[va],e[va],cif=np.cumsum(p,axis=1))
            for k in ('ctd','pairs','concordant','prediction_ties','ctd_half_ties'):
                require(abs(c[k]-r[k])<1e-12,'Recomputed metric mismatch '+k+' '+str(path))
    return r


def load_parent():
    require((OLD/'manifest.json').is_file(),'Phase 1 missing: '+str(OLD))
    require(sha(OLD/'manifest.json')==PARENT_MANIFEST_SHA,'Phase-1 manifest differs from the one audited on Dec 6. Do not mix experiments.')
    require(sha(OLD/'all_completed.csv')==PARENT_CSV_SHA,'Phase-1 completed CSV differs from audited file.')
    m=read_json(OLD/'manifest.json')
    require(m['mode']=='full' and m['base_commit']==BASE and m['categories']==11061 and m['n']==1981 and len(m['features'])==79,'Unexpected phase-1 protocol')
    require(m['splits']==read_json(OLD/'splits.json') and m['panels']==read_json(OLD/'candidate_panels.json'),'Parent split/panel files differ')
    check_splits(m['splits'],m['n'])
    # The exact phase-1 source files are required; never repair or overwrite them.
    for rel,h in m['sources'].items():
        path=ROOT/rel
        require(path.is_file() and sha(path)==h,'Original source changed/missing: '+rel)
    require(sys.version==m['environment']['python'],'Use same Python 3.13 interpreter as phase 1.')
    for name in ['numpy','pandas','scipy','scikit-learn','torch','matplotlib','sympy','PyYAML','tqdm']:
        require(importlib.metadata.version(name)==m['environment']['packages'][name],'Package version changed: '+name)
    # Import only AFTER exact source verification. No Docker requirement for KAN.
    sys.path.insert(0,str(PARENT))
    import benchmark as b
    require(Path(b.__file__).resolve()==PARENT/'benchmark.py','Wrong benchmark module')
    x,t,e,features=b.load_data()
    require(len(x)==1981 and int(e.sum())==888 and features==m['features'],'Dataset differs')
    require(b.splits(e)==m['splits'],'Regenerated partitions differ')
    panel,pairs=build_panel(m['panels']['kan1l'])
    # Verify historical winner configurations against local original logs when present.
    for row in panel[16:21]:
        o=int(row['historical_source'][1]); p=ROOT/b.KAN/'METABRIC'/'results_KAN1L_CTD'/f'itr_{o}'/'hyperparameters_log.json'
        if p.is_file():
            hp=read_json(p);hp.pop('out_path',None)
            require(hp==row['hp'],'Historical winner differs: '+str(p))
    return b,m,panel,pairs,x,t,e


def make_manifest(m,panel,pairs,smoke):
    return dict(version=1,mode='smoke' if smoke else 'selection',base_commit=BASE,
        parent_manifest_sha256=PARENT_MANIFEST_SHA,parent_csv_sha256=PARENT_CSV_SHA,
        sources=m['sources'],phase2_sources={p.name:sha(p) for p in sorted(HERE.glob('*.py'))},
        environment=m['environment'],n=m['n'],features=m['features'],categories=m['categories'],
        threads=m['threads'],predict_batch=m['predict_batch'],splits=m['splits'],panel=panel,pairs=pairs,
        primary=m['primary'],selection='mean of 15 inner best Ctd values; tie lower sample SD then candidate ID',
        policy='reuse verified exact phase-1 inner jobs only; 24 new candidates; same 15 splits and seeds; no outer refits, no holdout evaluation',
        limitations=['Post-benchmark architecture selection; 15 correlated validation scores are NOT independent test estimates.',
                     'No new estimate of generalization of the selected architecture until locked holdout evaluation.',
                     'Matched spline pairs differ only in k, but k changes parameter count; width/multiplication contrasts also change total width/parameter count.',
                     'METABRIC already historically explored; holdout not external.',
                     'Early stopping and ranking use same inner validation; this is selection, not unbiased performance estimation.'])


def load_reuse(b,m,panel,x,t,e,deep=True):
    with (OLD/'all_completed.csv').open(encoding='utf-8-sig',newline='') as f:
        csv_rows=list(csv.DictReader(f))
    require(len(csv_rows)==505,'Expected completed 505-job parent benchmark')
    old={}
    for row in csv_rows:
        if row['family']=='kan1l' and row['mode']=='inner':
            k=(int(row['candidate']),int(row['outer']),int(row['inner']))
            require(k not in old,'Duplicate original KAN job');old[k]=row
    require(set(old)=={(c,o,i) for c in range(8) for o in range(5) for i in range(3)},'Missing old KAN fits')
    records={};ledger=[]
    for o in range(5):
        for i in range(3):
            for c in range(8):
                key=(c,o,i);p=job_path(OLD,*key)
                r=verify_job(b,p,PARENT_MANIFEST_SHA,request(m,panel[c],o,i),x,t,e,deep=deep)
                for name in ['ctd','ctd_half_ties','pairs','concordant','prediction_ties','seed','best_step','parameters','elapsed_s']:
                    require(abs(float(old[key][name])-float(r[name]))<1e-9,'Original CSV differs from job: '+str(p))
                records[key]=dict(r,origin='reused',job_path=p.relative_to(ROOT).as_posix())
                ledger.append(dict(candidate=c,outer=o,inner=i,signature=r['signature'],completed_sha256=sha(p),job_path=p.relative_to(ROOT).as_posix(),artifacts=r['artifacts']))
            print(f'REUSE VERIFIED outer {o} inner {i}: {len(records)}/{REUSED}',flush=True)
    return records,ledger


def row_for_output(r):
    return {k:v for k,v in r.items() if k not in ['signature','attempt','artifacts']}


def rank_panel(panel,records):
    rank=[]
    for p in panel:
        c=p['candidate']; keys=[(c,o,i) for o in range(5) for i in range(3)]
        if not all(k in records for k in keys):continue
        rr=[records[k] for k in keys];vals=[r['ctd'] for r in rr];half=[r['ctd_half_ties'] for r in rr]
        steps=[r['best_step'] for r in rr];hp=p['hp']
        require(len({r['parameters'] for r in rr})==1,'Parameter count varies for same architecture')
        rank.append(dict(candidate=c,origin=p['origin'],parent=p['parent'],historical_source=p['historical_source'],n_fits=15,
            mean_ctd=statistics.mean(vals),sd_ctd_sample=statistics.stdev(vals),median_ctd=statistics.median(vals),
            min_ctd=min(vals),max_ctd=max(vals),mean_ctd_half_ties=statistics.mean(half),
            pooled_within_fold_ctd=sum(r['concordant'] for r in rr)/sum(r['pairs'] for r in rr),
            median_best_step=int(statistics.median(steps)),mean_best_step=statistics.mean(steps),best_at_8000=sum(s==8000 for s in steps),
            parameters=rr[0]['parameters'],mean_elapsed_s=statistics.mean(r['elapsed_s'] for r in rr),
            **{f'outer_{o}_inner_mean':statistics.mean(records[c,o,i]['ctd'] for i in range(3)) for o in range(5)},**hp))
    rank.sort(key=lambda r:(-r['mean_ctd'],r['sd_ctd_sample'],r['candidate']))
    for i,r in enumerate(rank,1):r['rank']=i
    return rank


def paired_rows(panel,pairs,records):
    results=[];details=[]
    for p in pairs:
        a,b=p['a'],p['b'];hp_a=panel[a]['hp'];hp_b=panel[b]['hp'];changed=p['changed']
        # Orient spline contrast as cubic minus linear, other pairs as variant minus anchor.
        if p['kind']=='spline_order' and hp_a['k']==3:
            a,b=b,a;hp_a,hp_b=hp_b,hp_a
        if not all((c,o,i) in records for c in (a,b) for o in range(5) for i in range(3)):continue
        diffs=[]
        for o in range(5):
            for i in range(3):
                x,y=records[a,o,i]['ctd'],records[b,o,i]['ctd'];diffs.append(y-x)
                details.append(dict(kind=p['kind'],a=a,b=b,outer=o,inner=i,ctd_a=x,ctd_b=y,delta_b_minus_a=y-x))
        results.append(dict(kind=p['kind'],changed=changed,a=a,b=b,value_a=hp_a[changed],value_b=hp_b[changed],
            n_pairs=15,mean_delta_b_minus_a=statistics.mean(diffs),sd_delta_sample=statistics.stdev(diffs),
            wins_b=sum(d>0 for d in diffs),ties=sum(d==0 for d in diffs),wins_a=sum(d<0 for d in diffs),
            parameters_a=records[a,0,0]['parameters'],parameters_b=records[b,0,0]['parameters']))
    return results,details


def save_summary(out,panel,pairs,records):
    ordered=[row_for_output(records[k]) for k in sorted(records)]
    atomic_csv(out/'all_completed.csv',ordered)
    rank=rank_panel(panel,records);atomic_csv(out/'architecture_summary_PARTIAL.csv',rank)
    pp,details=paired_rows(panel,pairs,records)
    atomic_csv(out/'paired_contrasts_PARTIAL.csv',pp)
    print(f'PROGRESS {len(records)}/{TOTAL} | reused {sum(r["origin"]=="reused" for r in records.values())} | new {sum(r["origin"]=="new" for r in records.values())}/{NEW} | full candidates {len(rank)}/{N_CAND}',flush=True)
    if len(records)!=TOTAL:return
    require(len(rank)==N_CAND and len(pp)==19 and len(details)==285,'Incomplete final summaries')
    atomic_csv(out/'architecture_summary_FINAL.csv',rank)
    atomic_csv(out/'paired_contrasts_FINAL.csv',pp);atomic_csv(out/'paired_contrasts_by_fold_FINAL.csv',details)
    chosen={}
    def choose(row,reason):
        c=row['candidate']; chosen.setdefault(c,{'candidate':c,'reasons':[],'hp':panel[c]['hp'],'mean_inner_ctd':row['mean_ctd'],'sd_inner_ctd':row['sd_ctd_sample'],'median_best_step':row['median_best_step'],'parameters':row['parameters']})['reasons'].append(reason)
    for r in rank[:3]:choose(r,'top 3 by mean inner Ctd')
    for k in (1,3):choose(next(r for r in rank if r['k']==k),f'best k={k}')
    choose(next(r for r in rank if r['mult_nodes_shared']==r['mult_nodes_CS']==0),'best additive-only architecture')
    # Matched spline counterpart for the leading architecture, if predeclared.
    top=rank[0]['candidate']
    for p in pairs:
        if p['kind']=='spline_order' and top in (p['a'],p['b']):
            other=p['b'] if top==p['a'] else p['a'];choose(next(r for r in rank if r['candidate']==other),'matched k counterpart of leader')
    atomic_json(out/'shortlist_FINAL.json',{'status':'selection only; no test/holdout evaluation',
        'leader':top,'selection_rule':'mean of 15 best inner Ctd, ties lower SD then ID','shortlist':list(chosen.values()),
        'next':'Freeze final model(s), choose refit steps on development only, then evaluate locked holdout in separate phase. No statistical equivalence/superiority claim.'})
    print('FINAL architecture ranking: selection scores, NOT independent test scores',flush=True)
    for r in rank:print(f"{r['rank']:2d} C{r['candidate']:02d} Ctd={r['mean_ctd']:.6f} SD={r['sd_ctd_sample']:.6f} k={r['k']} parameters={r['parameters']} median_step={r['median_best_step']}",flush=True)


def status():
    if not (OUT/'manifest.json').exists():print('Not prepared');return
    old=read_json(OUT/'reuse_ledger.json') if (OUT/'reuse_ledger.json').exists() else []
    done=[p for p in (OUT/'jobs').rglob('completed.json')] if (OUT/'jobs').exists() else []
    print(f'Recorded {len(old)+len(done)}/{TOTAL}; reused {len(old)}/{REUSED}; new {len(done)}/{NEW}')
    print('Status counts records only; use verify for full integrity audit.')
    print('FINAL ranking:',(OUT/'architecture_summary_FINAL.csv').is_file())


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('action',choices=['prepare','smoke','run','status','verify']);ap.add_argument('--max-new-jobs',type=int)
    args=ap.parse_args()
    if args.max_new_jobs is not None and (args.action!='run' or args.max_new_jobs<1):ap.error('--max-new-jobs positive and only for run')
    if args.action=='status':status();return
    smoke=args.action=='smoke';out=SMOKE if smoke else OUT
    out.mkdir(parents=True,exist_ok=True);lock=out/'RUNNING.lock'
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('Lock exists; verify no active process before removing: '+str(lock))
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    try:
        b,m,panel,pairs,x,t,e=load_parent();man=make_manifest(m,panel,pairs,smoke);mp=out/'manifest.json'
        if mp.exists():require(read_json(mp)==man,'Phase-2 manifest differs; do not overwrite or mix experiments')
        else:
            require(args.action!='verify','Cannot verify unprepared experiment')
            atomic_json(mp,man)
        msha=sha(mp)
        print('METABRIC 1981 patients; development 1584; reserved 397; no outer refits or holdout predictions',flush=True)
        print('Panel:',len(panel),'architectures;',TOTAL,'selection fits;',REUSED,'reused;',NEW,'new',flush=True)
        if smoke:
            # Two real-worker tests on distinct k, only two training steps. Isolated directory.
            for c in (8,11):
                r=panel[c];req=request(man,r,0,0,True);p=job_path(out,c,0,0)
                b.execute(out,man,'kan1l',0,c,0,'inner',req['train_indices'],req['eval_indices'],req['seed'],r['hp'],2,x,t,e,True)
                verify_job(b,p,msha,req,x,t,e,deep=True)
            print('SMOKE PASSED 2/2; no scientific results; separate directory',flush=True);return
        records,ledger=load_reuse(b,m,panel,x,t,e,deep=True)
        lp=out/'reuse_ledger.json'
        if lp.exists():require(read_json(lp)==ledger,'Original reuse ledger changed')
        else:atomic_json(lp,ledger)
        atomic_json(out/'candidate_panels.json',panel);atomic_json(out/'splits.json',m['splits']);atomic_json(out/'matched_pairs.json',pairs)
        expected={(c,o,i) for c in range(8,32) for o in range(5) for i in range(3)}
        for p in sorted((out/'jobs').rglob('completed.json')) if (out/'jobs').exists() else []:
            r=read_json(p);key=(r['candidate'],r['outer'],r['inner']);require(key in expected and key not in records and p==job_path(out,*key),'Unexpected or duplicate new job')
            c,o,i=key;req=request(man,panel[c],o,i);r=verify_job(b,p,msha,req,x,t,e,deep=args.action=='verify')
            records[key]=dict(r,origin='new',job_path=p.relative_to(ROOT).as_posix())
        save_summary(out,panel,pairs,records)
        if args.action=='verify':
            require(len(records)==TOTAL,'Verification: incomplete experiment')
            print('VERIFIED all 480 records, artifacts, inputs, normalizers and recomputed Ctd; not a new test evaluation',flush=True);return
        if args.action=='prepare':
            free=shutil.disk_usage(out).free/1024**3
            print(f'PREPARED; no training; disk free {free:.1f} GiB',flush=True)
            if free<15:print('WARNING: recommended >=15 GiB free before run; no automatic deletion',flush=True)
            return
        done=0
        for c in range(8,32):
            for o in range(5):
                for i in range(3):
                    key=(c,o,i)
                    if key in records:continue
                    req=request(man,panel[c],o,i)
                    print(f'NEW {len(records)-REUSED+1}/{NEW} C{c:02d} outer {o} inner {i}',flush=True)
                    r=b.execute(out,man,'kan1l',o,c,i,'inner',req['train_indices'],req['eval_indices'],req['seed'],panel[c]['hp'],8000,x,t,e,False)
                    p=job_path(out,*key);r=verify_job(b,p,msha,req,x,t,e,deep=False)
                    records[key]=dict(r,origin='new',job_path=p.relative_to(ROOT).as_posix());done+=1
                    save_summary(out,panel,pairs,records)
                    if args.max_new_jobs is not None and done>=args.max_new_jobs:
                        print('Job limit reached; restart same run command to continue',flush=True);return
        require(len(records)==TOTAL,'Incomplete selection')
        print('SELECTION COMPLETE 480/480; 120 reused, 360 newly trained; holdout untouched',flush=True)
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
