"""Synthetic tests; no patient data, training, Docker, or holdout access."""
import unittest, sys, tempfile
from pathlib import Path
import numpy as np
import final as f
sys.path.insert(0,str(f.PARENT))
from metrics import strict_ctd

class ProtocolTests(unittest.TestCase):
    def test_strict_pairs_and_ties(self):
        t=np.array([1,1,2,3,4]);e=np.array([1,0,1,0,1]);risk=np.array([.5,.4,.5,.3,.2]);pairs,w,ties=f.pair_matrices(t,e,risk=risk,first_event=2);v=strict_ctd(t,e,risk=risk,ph_first_event=2)
        self.assertEqual((pairs.sum(),w.sum(),ties.sum()),(v['pairs'],v['concordant'],v['prediction_ties']))
        cif=np.array([np.linspace(0,x,5) for x in [.9,.3,.6,.6,.2]])
        pairs,w,ties=f.pair_matrices(t,e,cif=cif);v=strict_ctd(t,e,cif=cif)
        self.assertEqual((pairs.sum(),w.sum(),ties.sum()),(v['pairs'],v['concordant'],v['prediction_ties']))
    def test_paired_bootstrap_exact_against_explicit_replicates(self):
        t=np.arange(1,9);e=np.array([1,1,0,1,0,1,1,0]);r=np.arange(8)[::-1].astype(float);r2=np.array([1,5,3,4,0,2,7,6.]);p,w,_=f.pair_matrices(t,e,risk=r,first_event=1);_,w2,_=f.pair_matrices(t,e,risk=r2,first_event=1)
        seed=999;reps=500;b,n=f.bootstrap(p,{'a':w,'b':w2},seed,reps);out={'a':[],'b':[]}
        for counts in np.random.default_rng(seed).multinomial(len(t),np.full(len(t),1/len(t)),size=reps):
            idx=np.repeat(np.arange(len(t)),counts)
            if not p[np.ix_(idx,idx)].any():continue
            for k,rr in [('a',r),('b',r2)]:out[k].append(strict_ctd(t[idx],e[idx],risk=rr[idx],ph_first_event=1)['ctd'])
        self.assertEqual(n,len(out['a']));np.testing.assert_array_equal(b['a'],out['a']);np.testing.assert_array_equal(b['b'],out['b'])
    def test_refit_inputs_no_eval_labels(self):
        x=np.arange(40.).reshape(10,4);t=np.arange(10);e=t%2
        for family in ['kan1l','mlp','kanmulti','cox','deepsurv']:
            req=dict(family=family,train_indices=list(range(6)),eval_indices=[6,7,8,9]);a,n=f.arrays(req,x,t,e)
            self.assertEqual(set(a),{'x_train','x_eval','t_train','e_train'});self.assertEqual(len(a['t_train']),6)
            if family=='deepsurv':np.testing.assert_allclose(n['offset'],x[:6].mean(axis=0));np.testing.assert_allclose(a['x_eval'],(x[6:]-n['offset'])/n['scale'],rtol=1e-6)
            else:np.testing.assert_array_equal(a['x_eval'],x[6:])
    def test_pmf_guard(self):
        p=np.full((2,11061),1.0000322/11061,dtype=np.float32);before=p.tobytes();self.assertLess(f.check_pmf(p,p.shape),1e-4);self.assertEqual(before,p.tobytes())
        for q in [p*np.nan,p*np.inf,-p,p*1.001,p[:,:-1]]:
            with self.assertRaises(RuntimeError):f.check_pmf(q,p.shape)
    def test_manifest_freeze_and_smoke_split(self):
        plan=f.read(f.PLAN);old={'splits':{'development':[0,1,2,3,4,5],'reserved_holdout':[6,7],'outer':[{'development':[0,1,2,3,4],'test':[5],'inner':[{'train':[0,1,2],'valid':[3,4]}]}]},'categories':9,'threads':4,'predict_batch':32,'environment':{}}
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);m=f.get_manifest(out,old,plan,False,True);self.assertEqual(m['eval_indices'],[6,7]);self.assertEqual(m,f.get_manifest(out,old,plan,False));p=dict(plan,seed=12)
            with self.assertRaises(RuntimeError):f.get_manifest(out,old,p,False)
            s=f.manifest(old,plan,True);self.assertFalse(set(s['train_indices']+s['eval_indices'])&{6,7});self.assertEqual(s['train_indices'],[0,1,2,3,4]);self.assertEqual(s['eval_indices'],[5])
            for model in plan['models']:
                r=f.request(s,model);self.assertEqual(r['mode'],'refit');self.assertEqual(r['steps'],0 if model['family']=='cox' else 2)
    def test_evaluation_end_to_end(self):
        from unittest.mock import patch
        import metrics, csv, contextlib, io
        class B:
            strict_ctd=staticmethod(metrics.strict_ctd);secondary=staticmethod(metrics.secondary);breslow=staticmethod(metrics.breslow);ph_survival=staticmethod(metrics.ph_survival)
            @staticmethod
            def atomic_csv(path,rows):
                fields=list(dict.fromkeys(k for r in rows for k in r))
                with path.open('w',newline='') as h:
                    w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
        plan=f.read(f.PLAN);plan['bootstrap_replicates']=100
        t=np.array([1,2,3,4,5,6,7,8,2,3,4,5,6,7,8,9]);e=np.array([1,1,1,0,1,1,0,1,1,0,1,1,0,1,0,1]);x=np.arange(32.).reshape(16,2)
        m={'mode':'frozen_holdout','plan':plan,'train_indices':list(range(8)),'eval_indices':list(range(8,16)),'categories':12}
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);f.write(out/'manifest.json',m);jobs={}
            for i,model in enumerate(plan['models']):
                p=out/model['id'];p.mkdir()
                if model['family'] in ('cox','deepsurv'):np.savez(p/'prediction.npz',risk_train=np.arange(8,dtype=float),risk_eval=np.roll(np.arange(8,dtype=float),i))
                else:
                    a=np.random.default_rng(i).uniform(size=(8,12));a=(a/a.sum(axis=1,keepdims=True)).astype(np.float32);np.savez(p/'prediction.npz',pmf_eval=a)
                jobs[model['id']]=({'best_step':model['steps'],'parameters':10,'wall_seconds':1.},p)
            with patch.object(f,'verify_job',side_effect=lambda b,out,m,model,x,t,e:jobs[model['id']]),contextlib.redirect_stdout(io.StringIO()):
                f.evaluate(B,out,m,x,t,e);r=f.read(out/'evaluation.json');self.assertEqual(len(r['metrics']),8);self.assertEqual(len(r['contrasts']),7);self.assertEqual(sum(c['role']=='primary' for c in r['contrasts']),1);self.assertEqual(len(r['pmf_sensitivity']),6);f.evaluate(B,out,m,x,t,e,verify=True)
                with self.assertRaises(RuntimeError):f.evaluate(B,out,m,x,t,e)
    def test_plan_fixed(self):
        p=f.read(f.PLAN);self.assertEqual(p['primary_model'],'KAN1L_C14');self.assertEqual(p['primary_comparator'],'MLP_C01');self.assertEqual(len(p['models']),8);self.assertEqual([x['steps'] for x in p['models']],[7800,7600,4800,1800,1600,200,400,0])

if __name__=='__main__':unittest.main(verbosity=2)
