"""One-time repair for the Cox smoke split. Does not fit or evaluate any model."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = {
    'final.py': '74fef7ec66cc230701ee7ee36cd9f7fd6529a29921ae1a9272d1722e3cdaa844',
    'test_final.py': '62b75fcffaa1494558295fabb8311f11ce85a03a8750a6b77012133fb9153a55',
    'frozen_plan.json': '829b112e772e8f80c1c9a24577922124fa7ed863101cc060773896a342ce3189',
}
OLD = "(sp['outer'][0]['inner'][0]['train'],sp['outer'][0]['inner'][0]['valid'])"
NEW = "(sp['outer'][0]['development'],sp['outer'][0]['test'])"
OLD_TEST = "'outer':[{'inner':[{'train':[0,1,2,3],'valid':[4,5]}]}]"
NEW_TEST = "'outer':[{'development':[0,1,2,3,4],'test':[5],'inner':[{'train':[0,1,2],'valid':[3,4]}]}]"
OLD_ASSERT = "s=f.manifest(old,plan,True);self.assertFalse(set(s['train_indices']+s['eval_indices'])&{6,7})"
NEW_ASSERT = OLD_ASSERT + ";self.assertEqual(s['train_indices'],[0,1,2,3,4]);self.assertEqual(s['eval_indices'],[5])"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def replace_once(src, old, new):
    require(src.count(old)==1, 'Expected source fragment differs; no automatic change')
    return src.replace(old,new,1)

def main():
    for name,h in EXPECTED.items():
        p=HERE/name
        require(p.is_file() and sha(p)==h, 'Original file missing or changed: '+name)
    smoke=HERE/'outputs'/'smoke_v1'
    hold=HERE/'outputs'/'holdout_v1'
    backup=HERE/'backup_before_cox_smoke_fix'
    require(not backup.exists(), 'Backup already exists; do not overwrite')
    for out in (smoke,hold):
        require(not (out/'RUNNING.lock').exists(), 'Active lock: '+str(out))
        require(not (out/'evaluation.json').exists(), 'An evaluation already exists: '+str(out))
    require(not (hold/'jobs').exists() or not any((hold/'jobs').rglob('*')), 'Holdout job data exists; refusing automatic migration')
    for out in (smoke,hold):
        if (out/'manifest.json').exists():
            m=json.loads((out/'manifest.json').read_text(encoding='utf-8-sig'))
            require(m['script_sha256']==EXPECTED['final.py'] and m['plan_sha256']==EXPECTED['frozen_plan.json'], 'Unexpected previous manifest: '+str(out))
    src=replace_once((HERE/'final.py').read_text(encoding='utf-8'),OLD,NEW)
    tests=replace_once((HERE/'test_final.py').read_text(encoding='utf-8'),OLD_TEST,NEW_TEST)
    tests=replace_once(tests,OLD_ASSERT,NEW_ASSERT)
    compile(src,'final.py','exec');compile(tests,'test_final.py','exec')
    # All checks before writes. Keep exact old scripts and outputs. No deletions.
    backup.mkdir()
    for name in ('final.py','test_final.py'):
        (backup/name).write_bytes((HERE/name).read_bytes())
    for out in (smoke,hold):
        if out.exists():out.rename(backup/out.name)
    for name,content in [('final.py',src),('test_final.py',tests)]:
        p=HERE/name;tmp=p.with_suffix('.fix.tmp');tmp.write_bytes(content.encode('utf-8'));tmp.replace(p)
    require(sha(HERE/'frozen_plan.json')==EXPECTED['frozen_plan.json'],'Frozen plan changed unexpectedly')
    (backup/'amendment.json').write_text(json.dumps({'change':'Smoke only: outer_0 inner_0 -> outer_0 development/test, both inside development; previous Cox outer fit succeeded','old_script_sha256':EXPECTED['final.py'],'new_script_sha256':sha(HERE/'final.py'),'frozen_plan_sha256':EXPECTED['frozen_plan.json'],'holdout_training_or_evaluation':'not performed by this repair'},indent=2),encoding='utf-8')
    print('PATCH OK: smoke partition changed only; frozen plan unchanged')
    print('Old scripts and outputs preserved in:',backup)
    print('Next: test_final.py, final.py prepare, final.py smoke')

if __name__=='__main__':main()
