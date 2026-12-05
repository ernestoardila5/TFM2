"""Phase 1: common-fold comparison of fixed DeepHit-KAN1L configurations.

Run from the existing DeepHit directory. No original files are edited.
No external test evaluation, no GPU changes, no pruning, no partial-run resume.
Completed fits are reused; interrupted fits restart. Original 8000-step schedule.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch
import sklearn
from sklearn.model_selection import StratifiedKFold, train_test_split
import import_data as impt
from class_DeepHit import Model_DeepHit
from get_main_CTD_1L import get_network_settings
from utils_eval_CTD import ctd_index

VERSION = 1
MAX_STEPS = 8000
VAL_EVERY = 200
PATIENCE = 5
GRID_STOP = 4000
GRID_FREQ = 400
PANEL_SEED = 20261205
HOLDOUT_SEED = 20261206
CV_SEED = 20261207
INIT_SEEDS = [7001, 7002, 7003]
N_FOLDS = 3
OLD_ROOT = Path('METABRIC/results_KAN1L_CTD')
OUT_ROOT = Path('METABRIC/architecture_selection_KAN1L_v1')
# Original log winners, verified against original RNG replay. 1-based RS IDs.
WINNER_RS = {0: 4, 1: 7, 2: 7, 3: 8, 4: 1}


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False, sort_keys=True)
    os.replace(tmp, path)


def atomic_csv(path, rows, fields):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def original_hp(rng):
    # Same RNG calls, in the same order, as get_random_hyperparameters in
    # main_RandomSearch_CTD_1L.py (uploaded final version). Even singleton
    # choices consume RNG state, so they must not be simplified away.
    return {
        'mb_size': rng.choice([32]),
        'iteration': 8000,
        'lr_train': 1e-4,
        'keep_prob': 0.6,
        'num_layers_shared': rng.choice([1]),
        'num_layers_CS': rng.choice([1]),
        'sum_nodes_shared': rng.choice([8, 16, 32, 64]),
        'mult_nodes_shared': rng.choice([0, 4, 8]),
        'sum_nodes_CS': rng.choice([8, 16, 32, 64]),
        'mult_nodes_CS': rng.choice([0, 4, 8]),
        'grid': rng.choice([5, 10, 15, 20, 30]),
        'k': rng.choice([1, 3]),
        'grid_eps': rng.choice([0.0, 0.02, 0.1, 0.5, 1.0]),
        'noise_scale': rng.choice([0.1, 0.3, 0.5]),
        'grid_range': rng.choice([[-1, 1], [-2, 2], [-3, 3]]),
        'sparse_init': rng.choice([False, True]),
        'mult_arity': 2,
        'alpha': 1.0, 'beta': 1.0, 'gamma': 0.0,
    }


def panel(n_candidates, old_root=OLD_ROOT):
    rng = random.Random(1234)
    candidates = []
    for outer in range(5):
        for rs in range(1, 9):
            hp = original_hp(rng)
            candidates.append({'candidate_id': f'O{outer}_RS{rs:02d}',
                               'original_outer': outer, 'original_rs': rs,
                               'original_winner': rs == WINNER_RS[outer],
                               'hyperparameters': hp})
    keys = [json.dumps(c['hyperparameters'], sort_keys=True) for c in candidates]
    if len(set(keys)) != len(keys):
        raise RuntimeError('Duplicate historical configurations: inspect before selection.')
    winners = [c for c in candidates if c['original_winner']]
    # Fail before training if the actual saved winners disagree with replay.
    for c in winners:
        p = old_root / f"itr_{c['original_outer']}" / 'hyperparameters_log.json'
        saved = json_read(p)
        expected = c['hyperparameters']
        diff = {k: {'expected': v, 'saved': saved.get(k)} for k, v in expected.items()
                if k not in saved or saved[k] != v}
        if diff:
            raise RuntimeError(f'Original winner does not match RNG replay: {p}\n{diff}')
    others = [c for c in candidates if not c['original_winner']]
    chosen = winners + random.Random(PANEL_SEED).sample(others, n_candidates - len(winners))
    # Fixed training order, independent of observed performance; historical
    # winner outer 2 first so the first measured fit is a known configuration.
    chosen.sort(key=lambda c: (c['candidate_id'] != 'O2_RS07', c['original_outer'], c['original_rs']))
    return chosen, candidates


def make_splits(label):
    y = np.asarray(label).reshape(-1)
    idx = np.arange(len(y))
    dev, holdout = train_test_split(idx, test_size=0.2, random_state=HOLDOUT_SEED, stratify=y)
    dev, holdout = np.sort(dev), np.sort(holdout)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    folds = []
    for f, (tr, va) in enumerate(skf.split(dev, y[dev]), 1):
        tr, va = dev[tr], dev[va]
        if np.intersect1d(tr, va).size or np.intersect1d(holdout, np.r_[tr, va]).size:
            raise RuntimeError('Split overlap')
        if not np.array_equal(np.sort(np.r_[tr, va]), dev):
            raise RuntimeError('Fold does not partition development set')
        folds.append({'fold': f, 'seed': INIT_SEEDS[f-1],
                      'train': tr.tolist(), 'valid': va.tolist()})
    if not np.array_equal(np.sort(np.concatenate([f['valid'] for f in folds])), dev):
        raise RuntimeError('Invalid CV coverage')
    return {'development': dev.tolist(), 'reserved_holdout': holdout.tolist(), 'folds': folds}


def code_fingerprints():
    names = ['main_RandomSearch_CTD_1L.py', 'get_main_CTD_1L.py',
             'class_DeepHit.py', 'MultKAN.py', 'KANLayer.py', 'Symbolic_KANLayer.py',
             'spline.py', 'import_data.py', 'utils.py', 'utils_eval_CTD.py',
             'LBFGS.py', 'hypothesis.py']
    return {p.name: sha256(p) for p in [Path(n) for n in names] + [Path(__file__)]}


def initialize(out, candidates, pool, splits, dims, args):
    manifest = {
        'version': VERSION, 'phase': 'smoke_only' if args.smoke else 'phase1_selection',
        'data_sha256': {str(p): sha256(p) for p in [
            Path('sample data/METABRIC/cleaned_features_final.csv'), Path('sample data/METABRIC/label.csv')]},
        'source_sha256': code_fingerprints(),
        'python': platform.python_version(), 'torch': str(torch.__version__),
        'numpy': np.__version__, 'sklearn': sklearn.__version__,
        'cpu_threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
        'device': 'cpu', 'n_patients': len(splits['development'])+len(splits['reserved_holdout']),
        'input_dims': dims, 'panel_seed': PANEL_SEED, 'holdout_seed': HOLDOUT_SEED,
        'cv_seed': CV_SEED, 'max_steps': MAX_STEPS,
        'executed_step_limit': VAL_EVERY if args.smoke else MAX_STEPS,
        'validation_every': VAL_EVERY, 'patience': PATIENCE,
        'grid_stop': GRID_STOP, 'grid_freq': GRID_FREQ,
        'selection_metric': 'mean of best validation Antolini Ctd across 3 common folds',
        'rank_tiebreak': 'lower sample SD, then candidate_id',
        'candidate_policy': '5 historical winners plus seeded random sample of remaining historical 40 configurations; no old scores used in new ranking',
        'candidates': candidates, 'splits': splits,
        'limitations': ['Historical METABRIC exploration: holdout is reserved for this new phase, not a virgin independent cohort.',
                        'Original loader defines prediction horizon from full dataset. No external test scores computed.',
                        'Same inner validation fold used for checkpoint selection and candidate ranking; scores are selection scores, not unbiased generalization estimates.',
                        'Only selected historical configurations compared; no claim of global optimality.'],
    }
    out.mkdir(parents=True, exist_ok=True)
    mf = out / 'manifest.json'
    if mf.exists():
        if json_read(mf) != manifest:
            raise RuntimeError('Manifest differs (data, code, environment or protocol changed). Do not mix runs. Keep old output intact.')
    else:
        if any(out.iterdir()):
            raise RuntimeError(f'Output directory is nonempty without manifest: {out}')
        atomic_json(mf, manifest)
    # Recreate these read-only protocol reports from manifest.
    atomic_json(out / 'candidate_panel.json', candidates)
    atomic_json(out / 'original_pool_40.json', pool)
    atomic_json(out / 'splits.json', splits)
    return sha256(mf)


def make_fold(data, times, labels, mask1, mask2, f):
    tr = np.asarray(f['train'], dtype=int)
    va = np.asarray(f['valid'], dtype=int)
    normalizer = impt.fit_normalizer(data[tr], norm_mode='standard')
    return {'train': tr, 'valid': va, 'normalizer': normalizer,
            'train_x': impt.apply_normalizer(data[tr], normalizer),
            'valid_x': torch.tensor(impt.apply_normalizer(data[va], normalizer), dtype=torch.float32),
            'times': times, 'labels': labels, 'mask1': mask1, 'mask2': mask2}


def train_one(c, f, fold, dims, run_dir, manifest_hash, smoke=False):
    hp = c['hyperparameters']
    seed = f['seed']
    run_dir.mkdir(parents=True, exist_ok=True)
    # These are new phase-1 files only. A partial fit is deliberately retrained
    # from scratch; we do not attempt to restore Adam or RNG mid-training.
    best_path = run_dir / 'model_best.pt'
    norm_path = run_dir / 'normalizer_best.npz'
    history_path = run_dir / 'validation_history.csv'
    for p in [best_path, norm_path, history_path]:
        if p.exists():
            p.unlink()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    start = time.perf_counter()
    # Same model, Adam, dropout, loss, numerical guards and grid schedule as
    # get_main_CTD_1L.py. Only explicit split indices and bookkeeping differ.
    model = Model_DeepHit(dims, get_network_settings(hp, seed=seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr_train'])
    np.savez(norm_path, **fold['normalizer'])
    best, best_step, stop_flag, avg_loss = -math.inf, 0, 0, 0.0
    history = []
    grid_seconds = validation_seconds = 0.0
    tr = fold['train']
    va = fold['valid']
    limit = VAL_EVERY if smoke else MAX_STEPS
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTRAIN {c['candidate_id']} | fold {f['fold']} | seed {seed} | n={len(tr)}/{len(va)} | trainable params={params:,}", flush=True)
    with (run_dir / 'grid_diagnostics.log').open('w', encoding='utf-8') as grid_log:
        for itr in range(limit):
            if stop_flag >= PATIENCE:
                break
            loc = np.random.choice(len(tr), int(hp['mb_size']), replace=False)
            idx = tr[loc]
            x_mb = torch.tensor(fold['train_x'][loc], dtype=torch.float32)
            k_mb, t_mb, m1_mb, m2_mb = [torch.tensor(fold[k][idx], dtype=torch.float32)
                                        for k in ('labels', 'times', 'mask1', 'mask2')]
            if itr < GRID_STOP and itr % GRID_FREQ == 0:
                t0 = time.perf_counter()
                grid_idx = np.random.choice(len(tr), min(256, len(tr)), replace=False)
                grid_x = torch.tensor(fold['train_x'][grid_idx], dtype=torch.float32)
                # Preserve all checks. Redirect only diagnostic printing.
                with contextlib.redirect_stdout(grid_log):
                    grid_log.write(f'\nSTEP {itr+1}\n')
                    model.update_grids(grid_x)
                grid_log.flush()
                grid_seconds += time.perf_counter() - t0
            loss = model.train_step(x_mb, t_mb, k_mb, m1_mb, m2_mb,
                                    hp['alpha'], hp['beta'], hp['gamma'], optimizer)
            avg_loss += float(loss)
            if (itr+1) % VAL_EVERY != 0:
                continue
            step = itr+1
            t0 = time.perf_counter()
            with torch.no_grad():
                pred = model.predict(fold['valid_x']).cpu().numpy()
                scores = [ctd_index(pred, fold['times'][va, 0], fold['labels'][va, 0], event=e+1)
                          for e in range(dims['num_Event'])]
            if not all(np.isfinite(s) and 0 <= s <= 1 for s in scores):
                raise RuntimeError(f'Invalid validation Ctd: {scores}')
            value = float(np.mean(scores))
            validation_seconds += time.perf_counter()-t0
            if value > best:
                best, best_step, stop_flag = value, step, 0
                tmp = best_path.with_suffix('.pt.tmp')
                torch.save(model.state_dict(), tmp)
                os.replace(tmp, best_path)
            else:
                stop_flag += 1
            row = {'step': step, 'loss': avg_loss/VAL_EVERY, 'valid_ctd': value,
                   'best_valid_ctd': best, 'best_step': best_step, 'patience_count': stop_flag,
                   'elapsed_s': time.perf_counter()-start}
            history.append(row)
            atomic_csv(history_path, history, list(row))
            print(f"  ITR {step:04d} | loss={row['loss']:.5f} | valid={value:.6f} | best={best:.6f} | patience={stop_flag}/{PATIENCE} | {row['elapsed_s']:.1f}s", flush=True)
            avg_loss = 0.0
    if not history or best_step <= 0 or not best_path.exists():
        raise RuntimeError('No valid checkpoint')
    row = {'manifest_sha256': manifest_hash, 'candidate_id': c['candidate_id'],
           'original_winner': c['original_winner'], 'fold': f['fold'], 'init_seed': seed,
           'train_n': len(tr), 'valid_n': len(va), 'best_step': best_step,
           'steps_executed': history[-1]['step'], 'best_valid_ctd': best,
           'trainable_params': params, 'elapsed_s': time.perf_counter()-start,
           'grid_seconds': grid_seconds, 'validation_seconds': validation_seconds,
           'stop_reason': 'early_stopping' if stop_flag >= PATIENCE else 'step_limit',
           'model_path': str(best_path), 'normalizer_path': str(norm_path),
           'model_sha256': sha256(best_path), 'normalizer_sha256': sha256(norm_path)}
    # Commit only after the fit finishes. No result file = no completed fit.
    atomic_json(run_dir / 'result.json', row)
    del model, optimizer
    return row


def run_dir_for(out, c, f):
    return out / 'runs' / c['candidate_id'] / f"fold_{f['fold']}"


def collect(out, candidates, folds, manifest_hash):
    rows = []
    for c in candidates:
        for f in folds:
            d = run_dir_for(out, c, f)
            p = d / 'result.json'
            if not p.exists():
                continue
            r = json_read(p)
            if (r['manifest_sha256'] != manifest_hash or r['candidate_id'] != c['candidate_id'] or
                r['fold'] != f['fold'] or r['init_seed'] != f['seed'] or
                not 0 <= r['best_valid_ctd'] <= 1):
                raise RuntimeError(f'Mismatched completed result: {p}')
            if not (d/'model_best.pt').is_file() or not (d/'normalizer_best.npz').is_file():
                raise RuntimeError(f'Completed result lacks checkpoint: {p}')
            rows.append(r)
    return rows


def summarize(out, candidates, folds, rows, smoke=False):
    target = 1 if smoke else len(candidates)*len(folds)
    if rows:
        atomic_csv(out / 'runs.csv', rows, list(rows[0]))
    by_id = {(r['candidate_id'], r['fold']): r for r in rows}
    ranking = []
    for c in candidates:
        rs = [by_id.get((c['candidate_id'], f['fold'])) for f in folds]
        if any(r is None for r in rs):
            continue
        scores = [r['best_valid_ctd'] for r in rs]
        ranking.append({'candidate_id': c['candidate_id'], 'original_winner': c['original_winner'],
                        **{f'fold_{i+1}_ctd': s for i, s in enumerate(scores)},
                        'mean_ctd': statistics.mean(scores), 'sd_ctd': statistics.stdev(scores),
                        'min_ctd': min(scores), 'max_ctd': max(scores),
                        'trainable_params': rs[0]['trainable_params'],
                        'total_seconds': sum(r['elapsed_s'] for r in rs)})
    ranking.sort(key=lambda r: (-r['mean_ctd'], r['sd_ctd'], r['candidate_id']))
    full = len(rows) == target and not smoke
    for i, r in enumerate(ranking, 1):
        r['rank'] = i
    if ranking:
        atomic_csv(out / 'ranking_partial.csv', ranking, ['rank']+[k for k in ranking[0] if k!='rank'])
    text = ['KAN1L PHASE 1 - COMMON FOLD SELECTION',
            f'Completed fits: {len(rows)}/{target}; fully evaluated candidates: {len(ranking)}/{len(candidates)}',
            'Selection metric: mean best validation Antolini Ctd; not external test performance.',
            f'Total measured fit hours: {sum(r["elapsed_s"] for r in rows)/3600:.3f}',
            'Smoke mode: no final selection.' if smoke else ('All candidates complete.' if full else 'PARTIAL: no definitive ranking or finalists yet.')]
    if rows:
        mean_s = statistics.mean(r['elapsed_s'] for r in rows)
        text += [f'Mean fit minutes: {mean_s/60:.2f}']
        if not smoke:
            text += [f'Estimated remaining hours at observed mean (not a guarantee): {mean_s*(target-len(rows))/3600:.2f}']
    if ranking:
        text += ['\nRank | Candidate | Fold1 | Fold2 | Fold3 | Mean | SD']
        text += [f"{r['rank']:>3} | {r['candidate_id']} | {r['fold_1_ctd']:.6f} | {r['fold_2_ctd']:.6f} | {r['fold_3_ctd']:.6f} | {r['mean_ctd']:.6f} | {r['sd_ctd']:.6f}" for r in ranking]
    if full:
        # Verify artifacts before publishing the complete table.
        for r in rows:
            if sha256(r['model_path']) != r['model_sha256'] or sha256(r['normalizer_path']) != r['normalizer_sha256']:
                raise RuntimeError(f"Checkpoint integrity failure: {r['candidate_id']} / {r['fold']}")
        atomic_csv(out/'ranking_FINAL.csv', ranking, ['rank']+[k for k in ranking[0] if k!='rank'])
        finalists = [{'rank': r['rank'], 'mean_ctd': r['mean_ctd'], 'sd_ctd': r['sd_ctd'],
                      **next(c for c in candidates if c['candidate_id']==r['candidate_id'])} for r in ranking[:3]]
        atomic_json(out/'finalists_top3.json', finalists)
        atomic_json(out/'phase1_winner.json', finalists[0])
        text += [f"\nPHASE-1 LEADER: {ranking[0]['candidate_id']}; provisional until phase 2.",
                 'No final test evaluation performed. No statistical superiority claim.']
    (out/'summary.txt').write_text('\n'.join(text)+'\n', encoding='utf-8')
    print('\n'.join(text[:7]), flush=True)
    if full:
        print('\n'.join(text[-2:]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--candidates', type=int, default=24, choices=range(5,41), metavar='5..40')
    ap.add_argument('--prepare-only', action='store_true', help='Freeze and verify protocol, no training')
    ap.add_argument('--max-new-runs', type=int, default=None, help='Stop safely after this many additional complete fits')
    ap.add_argument('--smoke', action='store_true', help='One 200-step smoke fit in separate output directory, never included in final ranking')
    args = ap.parse_args()
    if args.max_new_runs is not None and args.max_new_runs < 1:
        ap.error('--max-new-runs must be positive')
    candidates, pool = panel(args.candidates)
    print('Original 40 configurations reconstructed; all 5 saved winners verified.', flush=True)
    x_dim, (data, times, labels), (mask1, mask2) = impt.import_dataset_METABRIC()
    if len(data) != len(times) or len(data) != len(labels) or not np.isfinite(data).all() or not np.isfinite(times).all():
        raise RuntimeError('Unexpected or non-finite dataset')
    if set(np.unique(labels)) != {0, 1} or mask1.shape[1] != 1:
        raise RuntimeError('Expected single-event METABRIC with censoring')
    dims = {'x_dim': int(x_dim), 'num_Event': int(mask1.shape[1]), 'num_Category': int(mask1.shape[2])}
    splits = make_splits(labels)
    folds = splits['folds']
    out = OUT_ROOT / f'panel_{args.candidates:02d}' / ('SMOKE_ONLY' if args.smoke else 'phase1')
    manifest_hash = initialize(out, candidates, pool, splits, dims, args)
    # Only training/validation subjects are passed to model operations.
    # The existing loader still defines horizon from the entire original cohort.
    print(f'Dataset: n={len(data)}, x_dim={x_dim}, horizon={dims["num_Category"]}; CPU threads={torch.get_num_threads()}', flush=True)
    print(f'Frozen development={len(splits["development"])} | reserved holdout={len(splits["reserved_holdout"])} (NOT evaluated)', flush=True)
    for f in folds:
        tr, va = np.array(f['train']), np.array(f['valid'])
        print(f"Fold {f['fold']}: train {len(tr)} (events {int(labels[tr].sum())}) | valid {len(va)} (events {int(labels[va].sum())}) | seed {f['seed']}", flush=True)
    print(f'Panel: {len(candidates)} fixed configs, {1 if args.smoke else len(candidates)*len(folds)} planned fits; original code unchanged.', flush=True)
    print(f'Output: {out}', flush=True)
    rows = collect(out, candidates, folds, manifest_hash)
    summarize(out, candidates, folds, rows, smoke=args.smoke)
    if args.prepare_only:
        return
    # Lock against two concurrent processes writing the same phase directory.
    # Stale locks after a hard kill require manual removal only after checking no
    # other process is active. Ctrl+C is handled by finally.
    lock = out / 'RUNNING.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f'Another run may be active: {lock}. If it is a stale lock, remove only after verifying no training process is active.')
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(str(os.getpid()))
        rows = collect(out, candidates, folds, manifest_hash)
        completed = {(r['candidate_id'], r['fold']) for r in rows}
        cap = max(0, 1-len(rows)) if args.smoke else args.max_new_runs
        new = 0
        prepared = {}
        for c in candidates:
            for f in folds:
                key = (c['candidate_id'], f['fold'])
                if key in completed:
                    continue
                if cap is not None and new >= cap:
                    return
                if f['fold'] not in prepared:
                    prepared[f['fold']] = make_fold(data, times, labels, mask1, mask2, f)
                print(f'FIT {len(rows)+1}/{1 if args.smoke else len(candidates)*len(folds)}', flush=True)
                row = train_one(c, f, prepared[f['fold']], dims, run_dir_for(out,c,f), manifest_hash, smoke=args.smoke)
                rows.append(row)
                completed.add(key)
                new += 1
                print(f"DONE {row['candidate_id']} fold {row['fold']} | best={row['best_valid_ctd']:.6f} | {row['elapsed_s']/60:.2f} min", flush=True)
                summarize(out, candidates, folds, rows, smoke=args.smoke)
    except KeyboardInterrupt:
        print('\nInterrupted. Completed fits preserved; unfinished fit restarts on next run.', flush=True)
        raise SystemExit(130)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
