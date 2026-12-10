"""Local verification of the phase-2 coordinator. No real training, no Docker."""
import contextlib
import csv
import io
import json
import os
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import architecture as a

FIXTURE=Path(os.environ.get('KAN1L_TEST_FIXTURE',str(a.OLD)))
BENCHMARK=Path(os.environ.get('KAN1L_TEST_BENCHMARK',str(a.PARENT)))
sys.path.insert(0,str(BENCHMARK))
import benchmark as b

class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.man=a.read_json(FIXTURE/'manifest.json')
        cls.panel,cls.pairs=a.build_panel(cls.man['panels']['kan1l'])
        cls.old={}
        with (FIXTURE/'all_completed.csv').open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['family']!='kan1l' or r['mode']!='inner':continue
                for k in ['candidate','outer','inner','seed','best_step','parameters','concordant','pairs','prediction_ties']:r[k]=int(r[k])
                for k in ['ctd','ctd_half_ties','elapsed_s','wall_seconds']:r[k]=float(r[k])
                r['origin']='reused';cls.old[r['candidate'],r['outer'],r['inner']]=r
    def test_parent_frozen(self):
        self.assertEqual(a.sha(FIXTURE/'manifest.json'),a.PARENT_MANIFEST_SHA)
        self.assertEqual(a.sha(FIXTURE/'all_completed.csv'),a.PARENT_CSV_SHA)
        self.assertEqual(self.man['splits'],a.read_json(FIXTURE/'splits.json'))
        self.assertEqual(self.man['panels'],a.read_json(FIXTURE/'candidate_panels.json'))
    def test_panel(self):
        self.assertEqual(len(self.panel),32);self.assertEqual(len(self.pairs),19)
        self.assertEqual([r['hp'] for r in self.panel[:8]],self.man['panels']['kan1l'])
        self.assertEqual(len({a.canonical(r['hp']) for r in self.panel}),32)
        self.assertEqual(sum(p['kind']=='spline_order' for p in self.pairs),13)
        self.assertEqual([r['historical_source'] for r in self.panel[16:21]],['O0_RS04','O1_RS07','O2_RS07','O3_RS08','O4_RS01'])
        for p in self.pairs:
            x,y=[self.panel[p[k]]['hp'] for k in ('a','b')]
            self.assertEqual([k for k in x if x[k]!=y[k]],[p['changed']])
    def test_frozen_partitions(self):
        d,h=a.check_splits(self.man['splits'],1981)
        self.assertEqual((len(d),len(h)),(1584,397))
        for r in self.panel:
            for o in range(5):
                for i in range(3):
                    q=a.request(self.man,r,o,i);tr,va=set(q['train_indices']),set(q['eval_indices'])
                    self.assertFalse((tr|va)&h);self.assertFalse(tr&va)
                    self.assertFalse((tr|va)&set(self.man['splits']['outer'][o]['test']))
                    self.assertEqual(q['mode'],'inner');self.assertEqual(q['steps'],8000)
        self.assertEqual((a.TOTAL,a.REUSED,a.NEW),(480,120,360))
    def test_old_ranking(self):
        rank=a.rank_panel(self.panel,self.old)
        self.assertEqual(len(rank),8);self.assertEqual([r['candidate'] for r in rank],[6,4,2,5,1,3,0,7])
        for row in rank:
            self.assertEqual(row['mean_ctd'],statistics.mean(self.old[row['candidate'],o,i]['ctd'] for o in range(5) for i in range(3)))
    def synthetic_record(self,c,o,i):
        old=dict(self.old[c%8,o,i]);old.update(candidate=c,origin='new');return old
    def test_summary_and_pairs(self):
        r=dict(self.old);r.update({(c,o,i):self.synthetic_record(c,o,i) for c in range(8,32) for o in range(5) for i in range(3)})
        rank=a.rank_panel(self.panel,r);pp,detail=a.paired_rows(self.panel,self.pairs,r)
        self.assertEqual((len(rank),len(pp),len(detail)),(32,19,285))
        self.assertTrue(all(z['value_a']==1 and z['value_b']==3 for z in pp if z['kind']=='spline_order'))
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()):
            p=Path(d);a.save_summary(p,self.panel,self.pairs,self.old)
            self.assertFalse((p/'shortlist_FINAL.json').exists())
            a.save_summary(p,self.panel,self.pairs,r)
            j=a.read_json(p/'shortlist_FINAL.json');self.assertEqual(j['leader'],rank[0]['candidate']);self.assertTrue(j['shortlist'])
    def test_reuse_integrity_and_metric(self):
        # Construct a tiny, valid job with the real benchmark signature/checksum and Ctd functions.
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);attempt=p/'attempt_001';attempt.mkdir()
            x=np.arange(24,dtype=np.float64).reshape(6,4);t=np.array([1,2,3,1,2,3]);e=np.array([1,0,1,1,0,1]);tr=[0,1,2];va=[3,4,5]
            hp=self.panel[0]['hp'];q=dict(family='kan1l',mode='inner',outer=0,candidate=0,inner=0,seed=7001,hp=hp,steps=2,validation_every=2,categories=5,threads=4,predict_batch=32,train_indices=tr,eval_indices=va)
            a.atomic_json(attempt/'request.json',q)
            np.savez_compressed(attempt/'input.npz',x_train=x[tr],x_eval=x[va],t_train=t[tr],e_train=e[tr],t_eval=t[va],e_eval=e[va])
            np.savez(attempt/'normalizer.npz',mode='standard',offset=x[tr].mean(0),scale=x[tr].std(0))
            pmf=np.array([[.4,.4,.1,.05,.05],[.2,.2,.2,.2,.2],[.1,.1,.1,.3,.4]],dtype=np.float32)
            np.savez_compressed(attempt/'prediction.npz',pmf_eval=pmf)
            s=b.strict_ctd(t[va],e[va],cif=np.cumsum(pmf,axis=1));a.atomic_json(attempt/'worker_result.json',dict(history=[dict(step=2,loss=1.,valid_ctd=s['ctd'])],best_step=2,best_valid=s['ctd'],parameters=10))
            (attempt/'weights.pt').write_bytes(b'test placeholder, no actual weights');(attempt/'training.log').write_text('test')
            r=dict(signature=a.signature('manifest',q),attempt='attempt_001',family='kan1l',mode='inner',outer=0,candidate=0,inner=0,seed=7001,best_step=2,parameters=10,elapsed_s=1.,**s,artifacts={f.name:a.sha(f) for f in attempt.iterdir()})
            done=p/'completed.json';a.atomic_json(done,r)
            self.assertEqual(a.verify_job(b,done,'manifest',q,x,t,e,deep=True)['ctd'],s['ctd'])
            (attempt/'weights.pt').write_bytes(b'tampered')
            with self.assertRaises(RuntimeError):a.verify_job(b,done,'manifest',q,x,t,e,deep=True)
    def test_scheduler_resume(self):
        # Fake the heavy worker only: exercise actual orchestration, limits, and resume.
        class Fake:
            def __init__(self,test):self.test=test;self.calls=[]
            def execute(self,out,man,f,o,c,i,mode,tr,va,seed,hp,steps,x,t,e,smoke):
                self.test.assertEqual((f,mode,steps,smoke),('kan1l','inner',8000,False));self.test.assertGreaterEqual(c,8)
                self.calls.append((c,o,i));p=a.job_path(out,c,o,i);p.parent.mkdir(parents=True,exist_ok=True)
                a.atomic_json(p,self.test.synthetic_record(c,o,i));return a.read_json(p)
        fake=Fake(self);ledger=[{'candidate':c,'outer':o,'inner':i} for c,o,i in sorted(self.old)]
        final=[]
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stdout(io.StringIO()),patch.object(a,'OUT',Path(d)),patch.object(a,'ROOT',Path(d)),patch.object(a,'load_parent',return_value=(fake,self.man,self.panel,self.pairs,None,None,None)),patch.object(a,'load_reuse',side_effect=lambda *args,**kwargs:(dict(self.old),ledger)),patch.object(a,'verify_job',side_effect=lambda b,p,*args,**kwargs:a.read_json(p)),patch.object(a,'save_summary',side_effect=lambda out,p,q,r:final.append(len(r))):
            with patch.object(sys,'argv',['architecture.py','run','--max-new-jobs','1']):a.main()
            self.assertEqual(len(fake.calls),1);self.assertEqual(final[-1],121)
            with patch.object(sys,'argv',['architecture.py','run']):a.main()
            self.assertEqual(len(fake.calls),360);self.assertEqual(len(set(fake.calls)),360);self.assertEqual(final[-1],480)
            self.assertFalse((Path(d)/'RUNNING.lock').exists())
    def test_reject_modified_split(self):
        s=json.loads(json.dumps(self.man['splits']));s['outer'][0]['inner'][0]['train'][0]=s['reserved_holdout'][0]
        with self.assertRaises(RuntimeError):a.check_splits(s,1981)

if __name__=='__main__':unittest.main(verbosity=2)
