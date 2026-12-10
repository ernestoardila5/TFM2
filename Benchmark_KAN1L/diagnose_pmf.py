"""Diagnostic-only replay of C24 / outer 2 / inner 2. Run from Benchmark_KAN1L.
Does not alter any original source, manifests, attempts or completed records.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'Benchmark_Nested'
OUT = HERE / 'outputs' / 'kan1l_selection_v1'
JOB = OUT / 'jobs' / 'kan1l' / 'outer_2' / 'candidate_24' / 'inner_2'
WORKER = PARENT / 'fit_worker.py'
OLD_CHECK = "            if v.ndim!=3 or v.shape[1:]!=(1,categories) or not np.isfinite(v).all() or np.any(v<0) or not np.allclose(v.sum(axis=(1,2)),1,atol=2e-5): raise RuntimeError('Invalid PMF')"
NEW_CHECK = '''            if v.ndim!=3 or v.shape[1:]!=(1,categories) or not np.isfinite(v).all() or np.any(v<0) or not np.allclose(v.sum(axis=(1,2)),1,atol=2e-5):
                print('=== PMF DIAGNOSTIC ===', flush=True)
                print('validation step:', locals().get('step', 'see preceding training log'), 'batch start:', start, flush=True)
                print('shape:', v.shape, 'expected trailing shape:', (1,categories), 'dtype:', v.dtype, flush=True)
                finite = np.isfinite(v)
                print('NaN:', int(np.isnan(v).sum()), 'Inf:', int(np.isinf(v).sum()), 'negative:', int((v<0).sum()), flush=True)
                if finite.any():
                    print('finite min/max:', float(v[finite].min()), float(v[finite].max()), flush=True)
                if v.ndim==3 and v.shape[1:]==(1,categories):
                    sums32 = v.sum(axis=(1,2))
                    sums64 = v.sum(axis=(1,2),dtype=np.float64)
                    bad = (~finite.all(axis=(1,2))) | (v<0).any(axis=(1,2)) | (~np.isclose(sums32,1,atol=2e-5))
                    for j in np.flatnonzero(bad):
                        print('bad validation row:', start+int(j), 'sum32:', float(sums32[j]), 'sum64:', float(sums64[j]), 'nonfinite:', int((~finite[j]).sum()), 'negative:', int((v[j]<0).sum()), flush=True)
                print('normalized input finite:', bool(np.isfinite(a[start:start+req['predict_batch']]).all()), flush=True)
                for name, par in m.named_parameters():
                    if not torch.isfinite(par).all():
                        print('nonfinite parameter:', name, flush=True)
                for name, buf in m.named_buffers():
                    if not torch.isfinite(buf).all():
                        print('nonfinite buffer:', name, flush=True)
                print('=== END PMF DIAGNOSTIC ===', flush=True)
                raise RuntimeError('Invalid PMF')'''
# The step variable is in the enclosing neural function; add a separate print
# at the validation call so the exact failing step is available even on error.
STEP_LINE = "                p=predict(y); v=strict_ctd(z['t_eval'],z['e_eval'],cif=np.cumsum(p,axis=1))['ctd']; row['valid_ctd']=v"

def instrument(source):
    if source.count(OLD_CHECK)!=1 or source.count(STEP_LINE)!=1:
        raise RuntimeError('Unexpected worker source; diagnostic not applied')
    return source.replace(OLD_CHECK, NEW_CHECK).replace(STEP_LINE, "                print('DIAGNOSTIC validation step:',step,flush=True)\n"+STEP_LINE)


def main():
    if (OUT/'RUNNING.lock').exists():
        raise RuntimeError('RUNNING.lock exists. Do not run simultaneously with the benchmark.')
    manifest=json.loads((PARENT/'outputs'/'nested_v1'/'manifest.json').read_text(encoding='utf-8-sig'))
    sha=hashlib.sha256(WORKER.read_bytes()).hexdigest()
    if sha!=manifest['sources']['Benchmark_Nested/fit_worker.py']:
        raise RuntimeError('Original fit_worker.py SHA-256 differs; stop')
    attempts=sorted(p for p in JOB.glob('attempt_*') if (p/'request.json').is_file() and (p/'input.npz').is_file())
    if not attempts: raise RuntimeError('No failed attempt input found')
    src=attempts[-1]
    req=json.loads((src/'request.json').read_text(encoding='utf-8-sig'))
    if (req['family'],req['outer'],req['candidate'],req['inner'],req['mode'])!=('kan1l',2,24,2,'inner'):
        raise RuntimeError('Wrong request')
    diagroot=HERE/'diagnostics'; diagroot.mkdir(exist_ok=True)
    job=Path(tempfile.mkdtemp(prefix='C24_O2_I2_',dir=diagroot))
    for name in ('request.json','input.npz'): shutil.copy2(src/name,job/name)
    print('DIAGNOSTIC ONLY; original worker SHA256:',sha,flush=True)
    print('Source attempt:',src,flush=True)
    print('Isolated replay directory:',job,flush=True)
    print('Same seed:',req['seed'],'hp:',req['hp'],flush=True)
    code=compile(instrument(WORKER.read_text(encoding='utf-8')),str(WORKER),'exec')
    sys.dont_write_bytecode=True
    os.environ['MPLBACKEND']='Agg'
    sys.path.insert(0,str(PARENT)); sys.argv=[str(WORKER),str(job)]
    exec(code,{'__name__':'__main__','__file__':str(WORKER)})
    print('DIAGNOSTIC REPLAY FINISHED; no official completed record created',flush=True)

if __name__=='__main__': main()
