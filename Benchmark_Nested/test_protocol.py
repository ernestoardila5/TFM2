"""Local tests without training, Docker, real METABRIC or altering original models."""
import tempfile,unittest
from pathlib import Path
import numpy as np
from metrics import strict_ctd,km_censor,step,breslow,ph_survival,secondary
from benchmark import splits,panels,verify_done,atomic_json,sha,N_OUT,N_IN,N_CAND,FAMILIES

class ProtocolTests(unittest.TestCase):
    def test_strict_pairs_and_ties(self):
        t=np.array([1,2,2,3]);e=np.array([1,1,0,1]);r=np.array([2.,1.,1.,0.]);a=strict_ctd(t,e,risk=r)
        self.assertEqual(a['pairs'],4);self.assertEqual(a['ctd'],1.)
        a=strict_ctd(t,e,risk=np.zeros(4));self.assertEqual(a['ctd'],0.);self.assertEqual(a['ctd_half_ties'],.5)
        cif=np.tile(r[:,None],(1,4));self.assertEqual(strict_ctd(t,e,cif=cif)['ctd'],1.)
    def test_ph_zero_baseline(self):
        t=np.array([1,2,3]);e=np.ones(3);r=np.array([3.,2.,1.]);a=strict_ctd(t,e,risk=r,ph_first_event=2)
        self.assertAlmostEqual(a['ctd'],1/3);self.assertEqual(a['prediction_ties'],2)
    def test_exact_ctd_against_historical_loop(self):
        rng=np.random.default_rng(42);t=rng.integers(0,20,100);e=rng.integers(0,2,100);p=rng.random((100,25));p/=p.sum(1,keepdims=True);c=np.cumsum(p,axis=1);n=w=0
        for i in range(len(t)):
            if e[i]==1:
                j=np.where(t>t[i])[0];w+=np.sum(c[i,t[i]]>c[j,t[i]]);n+=len(j)
        self.assertEqual(strict_ctd(t,e,cif=c)['ctd'],w/n)
    def test_nested_partition(self):
        e=np.tile([0,1],1000);a=splits(e);d=a['development'];h=a['reserved_holdout'];self.assertEqual(len(h),400)
        self.assertEqual(len(d),1600);self.assertEqual(len(a['outer']),5)
        self.assertEqual(len(set(d)&set(h)),0)
        self.assertEqual(sorted(np.concatenate([o['test'] for o in a['outer']]).tolist()),sorted(d))
        for o in a['outer']:
            self.assertEqual(len(o['inner']),3);self.assertEqual(len(set(o['test'])&set(o['development'])),0)
            for i in o['inner']:
                self.assertEqual(len(set(i['train'])&set(i['valid'])),0);self.assertEqual(set(i['train'])|set(i['valid']),set(o['development']))
                self.assertEqual(len(set(i['train'])&set(h)),0)
    def test_panels(self):
        p=panels();self.assertEqual(p,panels());self.assertEqual(set(p),set(FAMILIES));self.assertEqual(len(p['cox']),1)
        for f in FAMILIES[1:]: self.assertEqual(len(p[f]),N_CAND)
        for a,b in zip(p['kan1l'],p['kanmulti']):
            self.assertEqual(a['num_layers_shared'],1);self.assertEqual(a['num_layers_CS'],1)
            self.assertIn(b['num_layers_shared'],[3,5]);self.assertIn(b['num_layers_CS'],[3,5]);self.assertEqual({k:v for k,v in a.items() if not k.startswith('num_layers')},{k:v for k,v in b.items() if not k.startswith('num_layers')})
        self.assertEqual(N_OUT*(1+4*(N_IN*N_CAND+1)),505)
    def test_km_and_breslow(self):
        t=np.array([1,2,3,4]);e=np.array([1,0,1,0]);u,g=km_censor(t,e)
        np.testing.assert_allclose(g,[1,2/3,2/3,0]);self.assertAlmostEqual(float(step(u,g,2,left=True)),1.)
        base=breslow(t,e,np.zeros(4));s=ph_survival(base,np.array([0.,1.]),[0,1,3]);self.assertTrue(np.all(np.diff(s,axis=1)<=0));self.assertTrue(np.all(s[0]>=s[1]));self.assertAlmostEqual(s[0,1],np.exp(-.25))
    def test_secondary(self):
        t=np.arange(1,101);e=np.tile([1,0],50);risk=-t/100.;base=breslow(t,e,risk);r=secondary(t,e,t,e,lambda g:ph_survival(base,risk,g),risk=risk)
        self.assertEqual(r['secondary_status'],'ok');self.assertEqual(r['ipcw_c_tau'],1.);self.assertTrue(0<=r['ibs']<=1.)
    def test_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'attempt_001').mkdir();f=p/'attempt_001'/'checkpoint';f.write_text('a');done=p/'completed.json';atomic_json(done,{'signature':'s','attempt':'attempt_001','artifacts':{'checkpoint':sha(f)}})
            self.assertIsNotNone(verify_done(done,'s'));f.write_text('b')
            with self.assertRaises(RuntimeError):verify_done(done,'s')
if __name__=='__main__':unittest.main(verbosity=2)
