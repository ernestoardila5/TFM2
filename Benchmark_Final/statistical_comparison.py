"""Read-only statistical analysis of frozen TFM phases 1 and 2. No holdout access."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

FAMILIES = ['kan1l','mlp','kanmulti','deepsurv','cox']
LIMIT = ('Exploratory only: five outer blocks share training patients. Architecture '
         'selection and early stopping use the same inner validation data; finalists '
         'are selected on these data. Nominal p-values are not confirmatory. '
         'A non-significant difference is not evidence of equivalence.')

def require(ok, msg):
    if not ok: raise RuntimeError(msg)

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def wilcoxon_enum(d):
    # Exact two-sided signed-rank reference distribution under independent,
    # symmetric differences, using midranks and dropping zero differences.
    # Rounding at 12 decimal places avoids artificial ties from subtraction.
    d = np.round(np.asarray(d, dtype=float),12)
    d = d[d != 0]
    if not len(d): return 0., 1., 0
    r = rankdata(abs(d))
    total = r.sum(); w = r[d>0].sum(); stat = min(w,total-w)
    sums = np.array([np.dot(bits,r) for bits in itertools.product([0,1],repeat=len(d))])
    p = float(np.mean(np.minimum(sums,total-sums)<=stat+1e-10))
    return float(stat),p,len(d)

def holm(p):
    p=np.asarray(p,dtype=float); order=np.argsort(p,kind='stable'); adj=np.empty(len(p))
    adj[order]=np.minimum(1,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return adj

def describe(d):
    d=np.asarray(d,dtype=float); z=np.round(d,12)
    return dict(n=len(d),mean_delta=float(d.mean()),sd_delta=float(d.std(ddof=1)),median_delta=float(np.median(d)),min_delta=float(d.min()),max_delta=float(d.max()),wins=int((z>0).sum()),ties=int((z==0).sum()),losses=int((z<0).sum()))

def omnibus(name,m):
    r=friedmanchisquare(*m.to_numpy().T)
    return dict(group=name,n_blocks=len(m),n_models=m.shape[1],chi2=float(r.statistic),df=m.shape[1]-1,p_asymptotic=float(r.pvalue),kendall_w=float(r.statistic/(len(m)*(m.shape[1]-1))),interpretation='exploratory; overlapping training sets; small n; selection bias for architecture groups')

def pair_rows(m, pairs, inner=None):
    rows=[]
    for a,b,meta in pairs:
        d=m[a]-m[b]; w,p,n=wilcoxon_enum(d)
        row=dict(model_A=a,model_B=b,**meta,**describe(d),W=w,p_raw=p,n_nonzero=n,min_attainable_p=min(1.,2/2**n))
        if inner is not None: row.update({'inner_'+k:v for k,v in describe(inner[a]-inner[b]).items()})
        rows.append(row)
    adjusted=holm([r['p_raw'] for r in rows])
    for r,p in zip(rows,adjusted):r.update(p_holm=float(p),nominal_reject_0_05=bool(p<.05),interpretation='exploratory only; no equivalence claim')
    return pd.DataFrame(rows)

def audit(root):
    p=root/'Benchmark_Nested'/'outputs'/'nested_v1'; q=root/'Benchmark_KAN1L'/'outputs'/'kan1l_selection_v1'; plan=read(root/'Benchmark_Final'/'frozen_plan.json')
    # Check frozen inputs actually used, without opening holdout or model weights.
    for path in [p/'all_completed.csv',p/'manifest.json',q/'all_completed.csv',q/'manifest.json',q/'shortlist_FINAL.json']:
        require(sha(path)==plan['inputs'][path.relative_to(root).as_posix()],'Frozen source mismatch: '+str(path))
    old,stage=read(p/'manifest.json'),read(q/'manifest.json'); sp=old['splits']
    require(sp==stage['splits'],'Different splits between phases')
    dev,held=set(sp['development']),set(sp['reserved_holdout']); require(len(dev)==1584 and len(held)==397 and not dev&held and dev|held==set(range(1981)),'Invalid partition')
    tests=[]
    for o in sp['outer']:
        tr,te=set(o['development']),set(o['test']);require(not tr&te and tr|te==dev,'Invalid outer');tests.extend(te);vs=[]
        for i in o['inner']:
            ti,vi=set(i['train']),set(i['valid']);require(not ti&vi and ti|vi==tr,'Invalid inner');vs.extend(vi)
        require(len(vs)==len(tr) and set(vs)==tr,'Invalid inner coverage')
    require(len(tests)==len(dev) and set(tests)==dev,'Invalid outer coverage')
    n=pd.read_csv(p/'all_completed.csv'); a=pd.read_csv(q/'all_completed.csv'); ref=n[n['mode']=='refit'].copy()
    require(len(n)==505 and len(ref)==25 and len(a)==480,'Incomplete experiments')
    o=pd.read_csv(p/'outer_scores_FINAL.csv'); cols=['outer','family','candidate','ctd','pairs','concordant','seed'];
    pd.testing.assert_frame_equal(ref[cols].sort_values(['outer','family']).reset_index(drop=True),o[cols].sort_values(['outer','family']).reset_index(drop=True),check_dtype=False,rtol=0,atol=1e-12)
    for d in [ref,a]:
        require(np.isfinite(d.ctd).all() and d.ctd.between(0,1).all() and (d.pairs>0).all() and np.allclose(d.ctd,d.concordant/d.pairs,rtol=0,atol=1e-12),'Invalid Ctd')
    require((ref.groupby('outer').pairs.nunique()==1).all() and (a.groupby(['outer','inner']).pairs.nunique()==1).all(),'Different comparable pairs')
    require(set(ref.family)==set(FAMILIES) and (a.family=='kan1l').all() and (a['mode']=='inner').all(),'Unexpected family/mode')
    fam=ref.pivot(index='outer',columns='family',values='ctd').reindex(index=range(5),columns=FAMILIES)
    inner=a.pivot(index=['outer','inner'],columns='candidate',values='ctd').reindex(index=pd.MultiIndex.from_product([range(5),range(3)],names=['outer','inner']),columns=range(32))
    require(not fam.isna().any().any() and not inner.isna().any().any(),'Missing fold score')
    cols=['outer','inner','candidate','ctd','pairs','concordant','seed','best_step','parameters']
    reused=n[(n.family=='kan1l')&(n['mode']=='inner')][cols].sort_values(cols[:3]).reset_index(drop=True)
    current=a[a.candidate<8][cols].sort_values(cols[:3]).reset_index(drop=True)
    pd.testing.assert_frame_equal(reused,current,check_dtype=False,rtol=0,atol=1e-12)
    for (o,i),g in a.groupby(['outer','inner']):require((g.seed==sp['outer'][o]['inner'][i]['seed']).all(),'Wrong inner seed')
    summary=pd.read_csv(q/'architecture_summary_FINAL.csv').set_index('candidate').sort_index()
    require(np.allclose(summary.mean_ctd,inner.mean(),atol=1e-12,rtol=0) and np.allclose(summary.sd_ctd_sample,inner.std(),atol=1e-12,rtol=0),'Architecture summary mismatch')
    short=read(q/'shortlist_FINAL.json'); finalists=[x['candidate'] for x in short['shortlist']]; require(finalists==[14,6,4,10] and short['leader']==14 and inner.mean().idxmax()==14,'Frozen shortlist mismatch')
    require(stage['pairs']==read(q/'matched_pairs.json') and len(stage['pairs'])==19,'Matched pairs mismatch')
    hp={x['candidate']:x['hp'] for x in stage['panel']}
    for v in stage['pairs']:
        require({k for k in hp[v['a']] if hp[v['a']][k]!=hp[v['b']][k]}=={v['changed']},'Invalid matched contrast')
    return fam,inner,finalists,stage,summary

def run(root,out):
    fam,inner,finalists,stage,summary=audit(root)
    # Five outer blocks, each averaged across its three inner folds. Not independent.
    inner.columns=[f'C{i:02d}' for i in inner.columns]; arch=inner.groupby(level='outer').mean(); names=[f'C{i:02d}' for i in finalists]
    glob=pd.DataFrame([omnibus('families_outer_test',fam),omnibus('all_32_architectures_inner_outer_means',arch),omnibus('four_finalists_inner_outer_means',arch[names])])
    f=pair_rows(fam,[(a,b,{}) for a,b in itertools.combinations(FAMILIES,2)])
    s=pair_rows(arch,[(a,b,{}) for a,b in itertools.combinations(names,2)],inner)
    matched=[]
    for v in stage['pairs']:
        a,b=v['a'],v['b']; key=v['changed']; h=stage['panel'];
        # For spline pairs use cubic minus linear; others variant minus parent.
        if key=='k' and h[b]['hp']['k']==1: a,b=b,a
        matched.append((f'C{b:02d}',f'C{a:02d}',dict(kind=v['kind'],changed=key,value_A=h[b]['hp'][key],value_B=h[a]['hp'][key])))
    c=pair_rows(arch,matched,inner)
    ranks=[]
    for label,m in [('families',fam),('architectures',arch),('finalists',arch[names])]:
        for name in m.columns:ranks.append(dict(group=label,model=name,mean_ctd=m[name].mean(),sd_across_outer_blocks=m[name].std(),mean_rank=m.rank(axis=1,ascending=False)[name].mean(),wins_rank1=int((m.rank(axis=1,ascending=False,method='min')[name]==1).sum())))
    out.mkdir(parents=True,exist_ok=True)
    files={'friedman_kendall.csv':glob,'wilcoxon_families_holm.csv':f,'wilcoxon_finalists_holm.csv':s,'wilcoxon_matched_architectures_holm.csv':c,'ranks.csv':pd.DataFrame(ranks),'family_outer_scores.csv':fam.reset_index(),'architecture_inner_scores.csv':inner.reset_index(),'architecture_outer_block_means.csv':arch.reset_index()}
    for name,d in files.items():d.to_csv(out/name,index=False,encoding='utf-8-sig')
    report='TFM - EXPLORATORY STATISTICAL COMPARISON\n'+LIMIT+'\n\nFive outer test scores for families; 5 means of 3 inner scores for architectures.\nHolm separately for 10 family pairs, 6 finalist pairs and 19 matched contrasts.\nNo holdout predictions/outcomes accessed; no model changed.\n\n'
    report+=glob.to_string(index=False)+'\n\n'+s[['model_A','model_B','mean_delta','wins','losses','W','p_raw','p_holm','inner_wins','inner_losses']].to_string(index=False)+'\n'
    (out/'statistical_summary.txt').write_text(report,encoding='utf-8')
    (out/'analysis_manifest.json').write_text(json.dumps(dict(version=1,source_sha256={rel:sha(root/rel) for rel in ['Benchmark_Final/frozen_plan.json','Benchmark_Nested/outputs/nested_v1/all_completed.csv','Benchmark_Nested/outputs/nested_v1/manifest.json','Benchmark_Nested/outputs/nested_v1/outer_scores_FINAL.csv','Benchmark_KAN1L/outputs/kan1l_selection_v1/all_completed.csv','Benchmark_KAN1L/outputs/kan1l_selection_v1/manifest.json','Benchmark_KAN1L/outputs/kan1l_selection_v1/shortlist_FINAL.json','Benchmark_KAN1L/outputs/kan1l_selection_v1/architecture_summary_FINAL.csv','Benchmark_KAN1L/outputs/kan1l_selection_v1/matched_pairs.json']},script_sha256=sha(Path(__file__)),numpy=np.__version__,pandas=pd.__version__,scipy=__import__('scipy').__version__,limitations=LIMIT,outputs={name:sha(out/name) for name in [*files,'statistical_summary.txt']}),indent=2),encoding='utf-8')
    print(report);print('STATISTICAL ANALYSIS COMPLETE:',out)

def self_test():
    for d in [[1,2,3,4,5],[1,2,-3,4,5],[-1,-2,3,-4,5]]:
        w,p,_=wilcoxon_enum(d); r=wilcoxon(d,method='exact');require(w==r.statistic and p==r.pvalue,'Wilcoxon mismatch')
    require(wilcoxon_enum([0,0,0,0,0])==(0.,1.,0),'All-zero failure')
    require(wilcoxon_enum([1,1,-1,0,0])==(2.,1.,3),'Tied-rank failure')
    require(np.allclose(holm([.03,.01,.04]),[.06,.03,.06]),'Holm failure')
    print('SELF-TEST PASSED: exact signed ranks, ties, zeros, Holm')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','self-test']);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent);p.add_argument('--output',type=Path);args=p.parse_args()
    if args.action=='self-test':self_test()
    else:run(args.root.resolve(),args.output or args.root/'Benchmark_Final'/'outputs'/'statistical_comparison_v1')
