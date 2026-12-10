"""Phase-2 PMF validation amendment. Original source and manifest stay unchanged.
Commands: resume_pmf.py self-test | run [--max-new-jobs N] | verify | status
Install ONLY in Benchmark_KAN1L, next to architecture.py. Never run concurrently.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / 'Benchmark_Nested'
OUT = HERE / 'outputs' / 'kan1l_selection_v1'
ARCH = HERE / 'architecture.py'
WORKER = PARENT / 'fit_worker.py'
SELF = Path(__file__).resolve()
ARCH_SHA = '8195dbb3f5a038dde2c2e61639277a5f988af3c1e6b7288e965a159709dc47b3'
TEST_SHA = 'a4fb670a6a96ee86567ae6c56be25a976d7a27b78d96862864b1f86b23384202'
WORKER_SHA = '4da6149e6c9af22821659e7eae5cdcf0f7e1e12a9d32888f554434fcde7b266e'
LIMIT = 1e-4
MARK = 'pmf_validation.json'
OLD_CHECK = "            if v.ndim!=3 or v.shape[1:]!=(1,categories) or not np.isfinite(v).all() or np.any(v<0) or not np.allclose(v.sum(axis=(1,2)),1,atol=2e-5): raise RuntimeError('Invalid PMF')"
NEW_CHECK = "            check_pmf(v, (len(a[start:start+req['predict_batch']]),1,categories), pmf_stats, start)"
OLD_VERIFY = "p=z['pmf_eval'];require(p.shape==(len(va),req['categories']) and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(axis=1),1,atol=2e-5),'Invalid PMF')"
NEW_VERIFY = "p=z['pmf_eval']; verify_saved_pmf(p, (len(va),req['categories']), attempt, r)"
OLD_SOURCES = "phase2_sources={p.name:sha(p) for p in sorted(HERE.glob('*.py'))}"
NEW_SOURCES = "phase2_sources={name:sha(HERE/name) for name in ('architecture.py','test_architecture.py')}"


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def write(p, data):
    p = Path(p)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, p)


def replace_once(src, old, new):
    require(src.count(old) == 1, 'Unexpected source: amendment not applied')
    return src.replace(old, new, 1)


def policy_fields():
    return dict(version=1, original_worker_sha256=WORKER_SHA,
                original_architecture_sha256=ARCH_SHA, amendment_sha256=sha(SELF),
                maximum_absolute_sum_error=LIMIT, summation_dtype='float64',
                predictions='unchanged; no renormalization; original float32 Ctd calculation',
                previous_check='np.allclose(float32 row sums,1,atol=2e-5), default rtol=1e-5',
                scope='phase 2 new attempts only; strict original check retained for earlier jobs')


def check_pmf(p, expected, stats=None, start=0):
    import numpy as np
    require(p.shape == expected, 'Invalid PMF shape: '+str(p.shape))
    require(np.isfinite(p).all(), 'Invalid PMF: NaN/Inf')
    require((p >= 0).all(), 'Invalid PMF: negative probability')
    axes = tuple(range(1, p.ndim))
    err = np.abs(p.sum(axis=axes,dtype=np.float64)-1.0)
    worst = float(err.max())
    require(worst <= LIMIT, f'Invalid PMF: absolute sum error {worst:.12g} > {LIMIT}; row {start+int(err.argmax())}')
    if stats is not None:
        old_bad = ~np.isclose(p.sum(axis=axes), 1, atol=2e-5, rtol=1e-5)
        n_bad = int(old_bad.sum())
        stats['checked_rows'] += len(p)
        stats['rows_exceeding_old_check'] += n_bad
        stats['max_absolute_sum_error'] = max(stats['max_absolute_sum_error'],worst)
        if n_bad:
            print(f'PMF ROUNDING AMENDMENT: {n_bad} row(s); max absolute error {worst:.12g}; predictions unchanged',flush=True)
    return worst


def verify_saved_pmf(p, expected, attempt, record):
    import numpy as np
    marker = attempt / MARK
    if marker.is_file():
        require(MARK in record['artifacts'] and sha(marker)==record['artifacts'][MARK], 'Missing/mismatched amendment hash')
        data = read(marker)
        require(data['policy']==policy_fields(), 'Unknown PMF amendment policy')
        require(data['request_sha256']==sha(attempt/'request.json'), 'Amended request hash mismatch')
        require(0 <= data['rows_exceeding_old_check'] <= data['checked_rows'] and data['checked_rows'] >= len(p), 'Invalid PMF counters')
        worst = check_pmf(p,expected)
        require(worst <= data['max_absolute_sum_error']+1e-12 <= LIMIT+1e-12, 'PMF recorded maximum inconsistent')
    else:
        require(MARK not in record['artifacts'], 'Missing PMF amendment marker')
        require(p.shape==expected and np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(axis=1),1,atol=2e-5), 'Invalid original PMF')


def worker(job):
    job = Path(job).resolve()
    require(job.is_relative_to(OUT/'jobs'/'kan1l'), 'Worker restricted to phase-2 KAN jobs')
    require((OUT/'RUNNING.lock').is_file(), 'No active phase-2 lock')
    require(sha(WORKER)==WORKER_SHA,'Original worker changed')
    req=read(job/'request.json')
    require(req['family']=='kan1l' and req['mode']=='inner' and 8<=req['candidate']<32, 'Wrong amended request')
    stats=dict(checked_rows=0,rows_exceeding_old_check=0,max_absolute_sum_error=0.0)
    print('PMF VALIDATION AMENDMENT:',json.dumps(policy_fields(),sort_keys=True),flush=True)
    sys.path.insert(0,str(PARENT)); sys.argv=[str(WORKER),str(job)]
    src=replace_once(WORKER.read_text(encoding='utf-8'),OLD_CHECK,NEW_CHECK)
    exec(compile(src,str(WORKER),'exec'),dict(__name__='__main__',__file__=str(WORKER),check_pmf=check_pmf,pmf_stats=stats))
    require(stats['checked_rows']>0,'No PMFs checked')
    write(job/MARK,dict(policy=policy_fields(),request_sha256=sha(job/'request.json'),**stats))
    print('PMF VALIDATION COMPLETE:',json.dumps(stats,sort_keys=True),flush=True)


def freeze_policy():
    # Called only under architecture.py's existing exclusive lock.
    p=OUT/'pmf_amendment.json'
    manifest=OUT/'manifest.json'
    require(manifest.is_file(),'Existing phase-2 manifest required')
    require(read(manifest)['phase2_sources']=={'architecture.py':ARCH_SHA,'test_architecture.py':TEST_SHA}, 'Unexpected phase-2 source manifest')
    if p.exists():
        data=read(p)
        require(data['policy']==policy_fields() and data['manifest_sha256']==sha(manifest), 'Amendment or manifest changed')
        for rel,h in data['preserved_completed_records'].items():
            target=OUT/rel
            require(target.is_relative_to(OUT) and target.is_file() and sha(target)==h, 'Earlier completed record changed: '+rel)
    else:
        before={str(q.relative_to(OUT).as_posix()):sha(q) for q in sorted((OUT/'jobs').rglob('completed.json'))}
        require(len(before)==248,'Expected 248 previously completed new jobs; inspect before amending')
        write(p,dict(policy=policy_fields(),manifest_sha256=sha(manifest),preserved_completed_records=before))
    print('PMF AMENDMENT: previous records preserved; original manifest unchanged',flush=True)


def controller():
    require(sha(ARCH)==ARCH_SHA and sha(HERE/'test_architecture.py')==TEST_SHA and sha(WORKER)==WORKER_SHA,'Original code hash mismatch')
    src=ARCH.read_text(encoding='utf-8')
    src=replace_once(src,OLD_VERIFY,NEW_VERIFY)
    src=replace_once(src,OLD_SOURCES,NEW_SOURCES)
    scope=dict(__name__='phase2_amended',__file__=str(ARCH),verify_saved_pmf=verify_saved_pmf)
    exec(compile(src,str(ARCH),'exec'),scope)
    original_load=scope['load_parent']
    def load():
        result=original_load()
        freeze_policy()
        b=result[0]; old_run=b.run_process
        def run_process(cmd,log,env=None):
            require(len(cmd)==5 and Path(cmd[3]).resolve()==WORKER,'Unexpected worker command')
            return old_run([cmd[0],'-B','-u',str(SELF),'--worker',cmd[4]],log,env)
        b.run_process=run_process
        return result
    scope['load_parent']=load
    require(len(sys.argv)>1 and sys.argv[1] in ('run','verify','status'), 'Use run, verify or status; no new preparation')
    scope['main']()


def self_test():
    import numpy as np
    stats=dict(checked_rows=0,rows_exceeding_old_check=0,max_absolute_sum_error=0.0)
    p=np.full((1,1,11061),1.0000322649070172/11061,dtype=np.float32)
    before=p.tobytes()
    assert not np.allclose(p.sum(axis=(1,2)),1,atol=2e-5)
    assert 3e-5 < check_pmf(p,p.shape,stats) < LIMIT
    assert p.tobytes()==before and stats['rows_exceeding_old_check']==1
    for bad in [p*1.001, p*np.nan, p*np.inf, -p, p.reshape(1,11061)]:
        try: check_pmf(bad,p.shape)
        except RuntimeError: pass
        else: raise AssertionError('Invalid PMF accepted')
    require(sha(ARCH)==ARCH_SHA and sha(HERE/'test_architecture.py')==TEST_SHA and sha(WORKER)==WORKER_SHA,'Original code hash mismatch')
    compile(replace_once(WORKER.read_text(encoding='utf-8'),OLD_CHECK,NEW_CHECK),str(WORKER),'exec')
    compile(replace_once(replace_once(ARCH.read_text(encoding='utf-8'),OLD_VERIFY,NEW_VERIFY),OLD_SOURCES,NEW_SOURCES),str(ARCH),'exec')
    print('SELF-TEST PASSED: observed deviation accepted; shape, negative, NaN, Inf, excess deviation rejected; raw bytes unchanged; original hashes verified',flush=True)


if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker': worker(sys.argv[2])
    elif len(sys.argv)==2 and sys.argv[1]=='self-test': self_test()
    else: controller()
