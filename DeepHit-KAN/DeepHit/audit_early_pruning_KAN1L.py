"""Retrospective audit of KAN1L random-search logs. Python standard library only.
No training, no checkpoint changes, no use of outer test scores.
"""
from pathlib import Path
import argparse
import csv
import itertools
import math
import re
import statistics as st
import sys

OUTER = re.compile(r'OUTER ITERATION\s+(\d+)', re.I)
RS = re.compile(r'\[RS\s+(\d+)\s*/\s*(\d+)\]', re.I)
STEP = re.compile(r'\|\|\s*ITR:\s*(\d+)', re.I)
UPDATE = re.compile(r'updated\.*\s*Ctd\s*=\s*(\d+(?:[.,]\d+)?)', re.I)
BEST = re.compile(r'Mejor C-index de validaci\S*\s+en itr\s+(\d+)\s*:\s*(\d+(?:[.,]\d+)?)', re.I)
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
CUTS = [200, 400, 600, 800, 1000, 1200, 1600, 2000, 2400, 3000, 4000, 6000]


def decode(path):
    b = path.read_bytes()
    if b.startswith((b'\xff\xfe', b'\xfe\xff')):
        return b.decode('utf-16')
    if b[:200].count(b'\x00') > 30:
        return b.decode('utf-16-le' if b[1:2] == b'\x00' else 'utf-16-be')
    for enc in ['utf-8-sig', 'cp1252', 'latin-1']:
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            pass
    raise ValueError('Cannot decode log')


def parse(path):
    groups, summaries = {}, {}
    outer = run = None
    for n, line in enumerate(decode(path).splitlines(), 1):
        line = ANSI.sub('', line)
        m = OUTER.search(line)
        if m:
            outer = int(m[1])
            if outer in groups:
                raise ValueError(f'Duplicate outer {outer} at line {n}')
            groups[outer] = []
            run = None
        m = RS.search(line)
        if m:
            if outer is None:
                raise ValueError(f'RS before outer at line {n}')
            run = {'outer': outer, 'rs': int(m[1]), 'expected': int(m[2]), 'steps': [], 'updates': []}
            groups[outer].append(run)
        m = STEP.search(line)
        if m and run is not None:
            run['steps'].append(int(m[1]))
        m = UPDATE.search(line)
        if m:
            if run is None or not run['steps']:
                raise ValueError(f'Unassociated Ctd update at line {n}')
            score = float(m[1].replace(',', '.'))
            run['updates'].append((run['steps'][-1], score))
        m = BEST.search(line)
        if m:
            summaries[int(m[1])] = float(m[2].replace(',', '.'))
            run = None
    if not groups:
        raise ValueError('No OUTER/RS blocks recognized')
    for o, runs in groups.items():
        if not runs or [r['rs'] for r in runs] != list(range(1, runs[0]['expected'] + 1)):
            raise ValueError(f'Outer {o}: incomplete or duplicate RS runs')
        if o not in summaries:
            raise ValueError(f'Outer {o}: missing final validation summary; incomplete log')
        for r in runs:
            if r['expected'] != len(runs) or not r['steps'] or not r['updates']:
                raise ValueError(f'Outer {o}, RS {r["rs"]}: missing steps/updates')
            if r['steps'] != list(range(200, r['steps'][-1]+1, 200)):
                raise ValueError(f'Outer {o}, RS {r["rs"]}: unexpected validation intervals')
            if r['updates'][0][0] != 200:
                raise ValueError(f'Outer {o}, RS {r["rs"]}: no initial Ctd at 200; cannot assume per-run records')
            if any(not (0 <= v <= 1) for _,v in r['updates']) or any(b[1] < a[1] for a,b in zip(r['updates'],r['updates'][1:])):
                raise ValueError(f'Outer {o}, RS {r["rs"]}: invalid/nonmonotonic record scores')
            r['stop'] = r['steps'][-1]
            r['final'] = max(v for _, v in r['updates'])
            r['best_step'] = next(t for t,v in r['updates'] if v == r['final'])
        if abs(max(r['final'] for r in runs) - summaries[o]) > 0.000051:
            raise ValueError(f'Outer {o}: reconstructed best does not match final summary')
    return groups


def at(r, budget):
    return max(v for t,v in r['updates'] if t <= budget)


def keep(runs, budget, k):
    # Conservative tie handling: retain every candidate tied at cutoff (rounded log scores).
    ordered = sorted(runs, key=lambda r: (-at(r, budget), r['rs']))
    threshold = at(ordered[min(k,len(ordered))-1], budget)
    return [r for r in ordered if at(r,budget) >= threshold]


def rank(values):
    ordered = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0]*len(values)
    i = 0
    while i < len(ordered):
        j = i+1
        while j < len(ordered) and values[ordered[j]] == values[ordered[i]]:
            j += 1
        for k in range(i,j):
            ranks[ordered[k]] = (i+1+j)/2
        i = j
    return ranks


def spearman(a,b):
    a,b = rank(a),rank(b)
    ma,mb = st.mean(a),st.mean(b)
    den = math.sqrt(sum((x-ma)**2 for x in a)*sum((x-mb)**2 for x in b))
    return sum((x-ma)*(y-mb) for x,y in zip(a,b))/den if den else None


def evaluate(runs, stages):
    # Stages are (cumulative iteration budget, target survivors).
    # Survivors continue from last training state; old early stops are respected.
    active = list(runs)
    prev = 0
    spent = 0
    for budget,k in stages:
        spent += sum(max(0,min(r['stop'],budget)-min(r['stop'],prev)) for r in active)
        active = keep(active,budget,k)
        prev = budget
    spent += sum(max(0,r['stop']-min(r['stop'],prev)) for r in active)
    baseline = sum(r['stop'] for r in runs)
    best = max(r['final'] for r in runs)
    retained = max(r['final'] for r in active)
    top3 = keep(runs,8000,3)
    ids = {r['rs'] for r in active}
    return {'retained':len(active), 'retained_rs':','.join(str(r['rs']) for r in active),
            'winner_retained':int(best == retained), 'regret':round(best-retained,6),
            'top3_retained':sum(r['rs'] in ids for r in top3), 'top3_count':len(top3),
            'baseline_steps':baseline,'simulated_steps':spent, 'saving_fraction':1-spent/baseline}


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def aggregate(detail):
    out=[]
    for key in dict.fromkeys(r['policy'] for r in detail):
        rows=[r for r in detail if r['policy']==key]
        baseline=sum(r['baseline_steps'] for r in rows)
        spent=sum(r['simulated_steps'] for r in rows)
        out.append({'policy':key,'outer_count':len(rows),'winner_kept':sum(r['winner_retained'] for r in rows),
                    'mean_regret':round(st.mean(r['regret'] for r in rows),6),'max_regret':max(r['regret'] for r in rows),
                    'top3_recall':round(sum(r['top3_retained'] for r in rows)/sum(r['top3_count'] for r in rows),6),
                    'baseline_steps':baseline,'simulated_steps':spent,'saving_pct':round(100*(1-spent/baseline),2)})
    return sorted(out,key=lambda r:(-r['winner_kept'],r['max_regret'],-r['saving_pct']))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--log',type=Path,default=Path('run_KAN1L_CTD_5x8.log'))
    p.add_argument('--out',type=Path,default=Path('METABRIC/early_pruning_audit_KAN1L'))
    p.add_argument('--minutes-full',type=float,default=None,help='Optional estimated minutes for 8000 iterations; NOT measured wall time')
    a=p.parse_args()
    if a.minutes_full is not None and a.minutes_full <= 0:
        p.error('--minutes-full must be positive')
    groups=parse(a.log)
    a.out.mkdir(parents=True,exist_ok=True)
    runs=[r for rs in groups.values() for r in rs]
    if any(len(rs)!=8 for rs in groups.values()):
        raise ValueError('This policy audit expects 8 candidates per outer')
    if set(groups)!=set(range(5)):
        raise ValueError('Expected exactly outer 0..4')
    records=[]; curves=[]; rank_rows=[]; detail=[]
    for o,rs in groups.items():
        for r in rs:
            records.append({'outer':o,'rs':r['rs'],'last_logged_step':r['stop'],'best_validation_ctd':r['final'],'first_step_at_rounded_best':r['best_step'],'n_improvement_records':len(r['updates']),**{f'best_at_{t}':at(r,t) for t in CUTS}})
            for t in range(200,8001,200):
                curves.append({'outer':o,'rs':r['rs'],'budget':t,'best_so_far_ctd':at(r,t),'already_stopped':int(t>r['stop'])})
        for t in CUTS:
            rho=spearman([at(r,t) for r in rs],[r['final'] for r in rs])
            rank_rows.append({'outer':o,'budget':t,'spearman_vs_final':rho})
            for k in [1,2,3,4,6]:
                detail.append({'outer':o,'policy':f'{t}:top{k}',**evaluate(rs,[(t,k)])})
        for t1,t2,k1,k2 in itertools.product([1000,1600,2000,2400],[3000,4000],[4,6],[2,3]):
            detail.append({'outer':o,'policy':f'{t1}:top{k1} -> {t2}:top{k2}',**evaluate(rs,[(t1,k1),(t2,k2)])})
    summary=aggregate(detail)
    rank_summary=[]
    for t in CUTS:
        vals=[r['spearman_vs_final'] for r in rank_rows if r['budget']==t and r['spearman_vs_final'] is not None]
        rank_summary.append({'budget':t,'n_valid_outers':len(vals),'mean_spearman':round(st.mean(vals),6) if vals else None,'min_spearman':round(min(vals),6) if vals else None})
    for name,rows in [('runs.csv',records),('best_so_far_curves.csv',curves),('ranking_per_outer.csv',rank_rows),('ranking_summary.csv',rank_summary),('policies_per_outer.csv',detail),('policies_summary.csv',summary)]:
        write_csv(a.out/name,rows)
    baseline=sum(r['stop'] for r in runs)
    lines=['AUDIT OF EARLY PRUNING - KAN1L / METABRIC',f'Log: {a.log}',f'Outers: {len(groups)} | Runs: {len(runs)}',f'Logged baseline iterations: {baseline:,} (maximum budget {8000*len(runs):,})',f'Average last logged step: {baseline/len(runs):.0f}',f'Runs ending before 8000: {sum(r["stop"]<8000 for r in runs)}', '', 'RANK CORRELATION: early best-so-far vs final best-so-far (within outer)', 'step  mean_rho  min_rho']
    for r in rank_summary:
        lines.append(f'{r["budget"]:5}  {r["mean_spearman"]!s:>8}  {r["min_spearman"]!s:>8}')
    lines.extend(['','TOP POLICIES (ranked by winners retained, maximum regret, then savings)', 'policy                               wins   max_regret  top3_recall  saving%'])
    for r in summary[:16]:
        lines.append(f'{r["policy"]:36} {r["winner_kept"]}/{len(groups)}    {r["max_regret"]:.6f}    {r["top3_recall"]:.3f}        {r["saving_pct"]:6.2f}')
    lines += ['','SELECTED ONE-STAGE CHECKS (top 2 and top 4)']
    for t in [1000,1600,2000,3000,4000]:
        for k in [2,4]:
            r=next(r for r in summary if r['policy']==f'{t}:top{k}')
            lines.append(f'{r["policy"]}: {r["winner_kept"]}/{len(groups)} winners; max regret={r["max_regret"]:.4f}; saving={r["saving_pct"]:.2f}%')
    if a.minutes_full:
        lines += ['',f'Illustrative baseline duration: {baseline/8000*a.minutes_full/60:.2f} h (constant time per iteration ASSUMED).']
    lines += ['', 'LIMITATIONS:', '- Records only show improvements, not every instantaneous validation score; we reconstruct running maxima, not raw learning curves.', '- Scores rounded to 4 decimals; all boundary ties retained. Reported winners are based on rounded scores.', '- Last logged step is a proxy for iterations actually executed. Savings assume continuation of full optimizer/RNG/grid state and original stopping rules.', '- No measured wall-clock timings in this log. Architecture cost varies; iteration savings are NOT wall-time savings.', '- Different candidate sets and data across outers; rankings compared within each outer only.', '- Retrospective five groups of eight; the best simulated policy is exploratory and may overfit these logs. No guarantee for 24 or 40 new candidates or multi-fold averaged rankings.', '- Outer test scores are ignored. No architecture selected for final evaluation by this script.']
    report='\n'.join(lines)+'\n'
    (a.out/'summary.txt').write_text(report,encoding='utf-8')
    print(report)
    print('Output:',a.out.resolve())

if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError) as e:
        print('AUDIT FAILED:',e,file=sys.stderr)
        sys.exit(1)
