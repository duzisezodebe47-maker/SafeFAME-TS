"""Read frozen round-14 arrays; write only this extension's new output directory."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CANDIDATES = ('Last', 'Ridge', 'DLinear')
EVALUATED = ('SelectedNumeric', 'DirectFusion')
BOUNDARIES = ('2021-12-28', '2022-12-27', '2024-05-14', '2026-09-22')
COVERAGES = np.arange(1, 11) / 10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def disagreement(predictions, scale):
    """Population SD across three frozen candidates, then mean over H steps."""
    return np.std(np.stack([predictions[k] for k in CANDIDATES]), axis=0, ddof=0).mean(axis=1) * scale


def decision_threshold(predictions, scale):
    """No labels accepted: freeze the q75 of decision-period candidate scores."""
    return float(np.quantile(disagreement(predictions, scale), .75, method='linear'))


def losses(truth, predictions):
    return {name: {'mse': ((predictions[name] - truth) ** 2).mean(axis=1),
                   'mae': np.abs(predictions[name] - truth).mean(axis=1)}
            for name in EVALUATED}


def group_metrics(h, score, change, loss):
    output = []
    masks = [('all', np.ones(len(score), dtype=bool)), ('low', ~score), ('high', score)]
    changes = [('all', np.ones(len(score), dtype=bool)), ('stable', ~change), ('large', change)]
    for dname, dmask in masks:
        for cname, cmask in changes:
            mask = dmask & cmask
            n = int(mask.sum())
            for model in EVALUATED:
                output.append(dict(horizon=h, disagreement_group=dname, change_group=cname,
                    model=model, origins=n, mse=float(loss[model]['mse'][mask].mean()) if n else '',
                    mae=float(loss[model]['mae'][mask].mean()) if n else '',
                    small_group=bool(n < 20)))
    # Weighted high/low groups must exactly reconstruct all-test error.
    for model in EVALUATED:
        for metric in ('mse', 'mae'):
            a = [r for r in output if r['model'] == model and r['change_group'] == 'all']
            total = next(r for r in a if r['disagreement_group'] == 'all')
            pieces = [r for r in a if r['disagreement_group'] != 'all']
            require(sum(r['origins'] for r in pieces) == total['origins'], 'group count mismatch')
            value = sum(r['origins'] * r[metric] for r in pieces if r['origins']) / total['origins']
            require(np.isclose(value, total[metric], rtol=0, atol=1e-12), 'weighted metric mismatch')
    return output


def retention_curves(h, scores, volatility, origins, loss, draws, seed):
    """Random subsets use common nested permutations for both models and metrics."""
    n = len(origins)
    rng = np.random.default_rng(np.random.SeedSequence([seed, h]))
    random_orders = np.stack([rng.permutation(n) for _ in range(draws)])
    orders = {'disagreement': np.lexsort((origins, scores)),
              'volatility13': np.lexsort((origins, volatility))}
    rows = []
    for coverage in COVERAGES:
        k = int(np.ceil(float(coverage) * n - 1e-10))
        for method in ('disagreement', 'volatility13', 'random'):
            for model in EVALUATED:
                row = dict(horizon=h, method=method, requested_coverage=float(coverage),
                           retained=k, actual_coverage=k/n, model=model, random_draws=draws if method == 'random' else 0)
                for metric in ('mse', 'mae'):
                    values = loss[model][metric]
                    if method == 'random':
                        repeats = values[random_orders[:, :k]].mean(axis=1)
                        row[metric] = float(repeats.mean())
                        row[metric + '_mc025'], row[metric + '_mc975'] = map(float, np.quantile(repeats, [.025, .975], method='linear'))
                    else:
                        row[metric] = float(values[orders[method][:k]].mean())
                        row[metric + '_mc025'] = row[metric + '_mc975'] = ''
                rows.append(row)
    return rows


def load_task(root, h, part):
    consumed = []

    def path(relative):
        p = root / relative
        require(p.is_file(), f'Missing original evidence: {relative}')
        consumed.append(p)
        return p

    def array(relative):
        return np.load(path(relative), allow_pickle=False)

    numeric = read_csv(path('prepared/numeric.csv'))
    dates = np.array([r['map_date'] for r in numeric], dtype='datetime64[D]')
    raw = np.array([float(r['dsci']) for r in numeric])
    require(len(raw) == 1395 and dates[0] == np.datetime64('2000-01-04') and dates[-1] == np.datetime64(BOUNDARIES[-1]), 'numeric identity/coverage mismatch')
    require(np.all(np.diff(dates).astype(int) == 7) and np.isfinite(raw).all() and np.all((raw >= 0) & (raw <= 500)), 'invalid numeric history')
    scaler = read_json(path(f'prepared/h{h}/scaler.json'))
    mean, scale = float(scaler['mean']), float(scaler['std'])
    require(np.isfinite([mean, scale]).all() and scale > 0 and scaler['fit_through'] == BOUNDARIES[0], 'invalid/or wrong-period scaler')
    training = raw[dates <= np.datetime64(BOUNDARIES[0])]
    require(np.isclose(mean, training.mean(), atol=1e-10, rtol=0) and np.isclose(scale, training.std(ddof=0), atol=1e-10, rtol=0), 'scaler does not match training-only numeric history')
    prepared_manifest = read_json(path('prepared/MANIFEST.json'))
    model_seal = read_json(path(f'models/h{h}/selection_seal.json'))
    fixed_commitment = read_json(path(f'evaluation/h{h}/fixed_commitment.json'))
    blocks = {}
    for part in (part,):
        folder = f'prepared/h{h}/' + ('selection' if part == 'selection' else 'test_features')
        metadata = read_csv(path(folder + '/metadata.csv'))
        indices = np.array([int(r['origin_index']) for r in metadata])
        require(len(np.unique(indices)) == len(indices) and np.all(np.diff(indices) > 0), f'{part}: duplicate or unordered origins')
        require(np.all(indices >= 52) and np.all(indices + h <= len(raw)), f'{part}: origin out of range')
        target_dates = np.array([r['target_date'] for r in metadata], dtype='datetime64[D]')
        target_ends = np.array([r['target_end'] for r in metadata], dtype='datetime64[D]')
        require(np.array_equal(target_dates, dates[indices]) and np.array_equal(target_ends, dates[indices+h-1]), f'{part}: date/origin mismatch')
        # Each full target window must stay within its declared original segment.
        for segment, left, right in [('train', None, BOUNDARIES[0]), ('calibration', BOUNDARIES[0], BOUNDARIES[1]),
                                      ('decision', BOUNDARIES[1], BOUNDARIES[2]), ('test', BOUNDARIES[2], BOUNDARIES[3])]:
            mask = np.array([r['segment'] == segment for r in metadata])
            require(np.all(target_ends[mask] <= np.datetime64(right)), f'{part}: target crosses {segment} end')
            if left:
                require(np.all(target_dates[mask] > np.datetime64(left)), f'{part}: target crosses {segment} start')
        require(all(r['segment'] in (('train', 'calibration', 'decision') if part == 'selection' else ('test',)) for r in metadata), f'{part}: invalid segment')
        x = array(folder + '/x.npy')
        truth = array(f'prepared/h{h}/selection/y.npy' if part == 'selection' else f'prepared/h{h}/test_truth.npy')
        require(x.shape == (len(indices), 52) and truth.shape == (len(indices), h), f'{part}: input/target shape mismatch')
        require(np.isfinite(x).all() and np.isfinite(truth).all(), f'{part}: nonfinite data')
        expected_x = (raw[indices[:, None] + np.arange(-52, 0)]-mean)/scale
        expected_y = (raw[indices[:, None] + np.arange(h)]-mean)/scale
        require(np.allclose(x, expected_x, rtol=0, atol=1e-10) and np.allclose(truth, expected_y, rtol=0, atol=1e-10), f'{part}: numeric/x/truth alignment mismatch')
        prediction_path = f'models/h{h}/selection_predictions.npz' if part == 'selection' else f'evaluation/h{h}/fixed_predictions.npz'
        with array(prediction_path) as frozen:
            require(np.array_equal(frozen['origins'], indices), f'{part}: NPZ origins differ from metadata order')
            pred = {name: frozen[name].copy() for name in set(CANDIDATES + EVALUATED)}
        require(all(v.shape == truth.shape and np.isfinite(v).all() for v in pred.values()), f'{part}: prediction shape/nonfinite mismatch')
        require(np.allclose(pred['Last'], np.repeat(x[:, -1:], h, axis=1), atol=1e-10, rtol=0), f'{part}: Last identity mismatch')
        expected_selected = 'Last' if h == 4 else 'PatchTST'
        require(model_seal['selected_numeric'] == expected_selected, 'selected model differs from v7')
        if expected_selected == 'Last':
            require(np.allclose(pred['SelectedNumeric'], pred['Last'], atol=1e-12, rtol=0), 'SelectedNumeric != sealed Last')
        mask = np.array([r['segment'] == ('decision' if part == 'selection' else 'test') for r in metadata])
        expected_n = ({4: 69, 12: 61} if part == 'selection' else {4: 120, 12: 112})[h]
        require(int(mask.sum()) == expected_n, f'{part}: v7 origin count mismatch')
        blocks['decision' if part == 'selection' else 'test'] = {
            'origins': indices[mask], 'truth': truth[mask], 'pred': {k: v[mask] for k,v in pred.items()},
            'metadata': [r for r,keep in zip(metadata, mask) if keep]}
    if part == 'test':
        require(sha(root/f'evaluation/h{h}/fixed_predictions.npz') == fixed_commitment['prediction_sha256'], 'test fixed commitment mismatch')
    require(fixed_commitment['test_labels_read'] is False, 'unexpected original fixed commitment flag')
    # Validate only consumed original files; do not run legacy writers or load models.
    for p in consumed:
        if p.is_relative_to(root/'prepared') and p.name != 'MANIFEST.json':
            rel = p.relative_to(root/'prepared').as_posix()
            require(rel in prepared_manifest['files'] and sha(p) == prepared_manifest['files'][rel], f'prepared manifest mismatch: {rel}')
    if part == 'selection':
        rel = 'selection_predictions.npz'
        require(sha(root/f'models/h{h}'/rel) == model_seal['files'][rel], 'selection prediction seal mismatch')
    registered = read_json(HERE/'reference_inputs.json')['files']
    for p in consumed:
        rel = p.relative_to(root).as_posix()
        require(rel in registered and sha(p) == registered[rel], f'Pinned source-registry mismatch: {rel}')
    return blocks, raw, dates, mean, scale, consumed


def analyze(root, output, draws=1000, seed=2026):
    require(output.resolve().is_relative_to(HERE), 'Output must remain inside this new extension directory')
    require(not output.resolve().is_relative_to(root), 'Output cannot be inside the original evidence directory')
    require(not output.exists(), 'Refuse to overwrite output; choose a new --out directory')
    all_groups, all_curves, all_origins, thresholds, hashes = [], [], [], [], {}
    for h in (4, 12):
        task, raw, dates, mean, scale, consumed = load_task(root, h, 'selection')
        hashes.update({p.relative_to(root).as_posix(): sha(p) for p in consumed})
        decision = task['decision']
        decision_score = disagreement(decision['pred'], scale)
        # This threshold uses decision predictions, never decision or test truth.
        threshold = decision_threshold(decision['pred'], scale)
        # The test-truth NPY is first loaded only after the threshold is fixed.
        task, raw, dates, mean, scale, consumed = load_task(root, h, 'test')
        hashes.update({p.relative_to(root).as_posix(): sha(p) for p in consumed})
        test = task['test']
        score = disagreement(test['pred'], scale)
        high = score >= threshold
        origins = test['origins']
        volatility = np.std(raw[origins[:, None] + np.arange(-13, 0)], axis=1, ddof=0)
        change = np.abs(raw[origins+h-1] - raw[origins-1])
        large = change >= 20
        loss = losses(test['truth'], test['pred'])
        reported = {4: {'SelectedNumeric': (.096329, .236244), 'DirectFusion': (.094477, .236855)},
                    12: {'SelectedNumeric': (.521220, .550486), 'DirectFusion': (.476433, .571977)}}
        for model in EVALUATED:
            values = [loss[model][metric].mean() for metric in ('mse', 'mae')]
            require(np.allclose(values, reported[h][model], rtol=0, atol=5.01e-7), 'Full-test metrics do not round to the v7 paper values')
        all_groups.extend(group_metrics(h, high, large, loss))
        all_curves.extend(retention_curves(h, score, volatility, origins, loss, draws, seed))
        thresholds.append(dict(horizon=h, decision_origins=len(decision_score), quantile=.75,
                               method='linear', threshold_dsci=threshold, high_rule='score >= threshold', ddof=0))
        for i, origin in enumerate(origins):
            row = dict(horizon=h, origin_index=int(origin), target_date=test['metadata'][i]['target_date'],
                       target_end=test['metadata'][i]['target_end'], last_observed_date=str(dates[origin-1]),
                       last_observed_dsci=float(raw[origin-1]), disagreement_dsci=float(score[i]),
                       threshold_dsci=threshold, high_disagreement=bool(high[i]), volatility13_dsci=float(volatility[i]),
                       actual_abs_end_change_dsci=float(change[i]), large_change=bool(large[i]))
            row.update({f'{model}_{metric}':float(loss[model][metric][i]) for model in EVALUATED for metric in ('mse','mae')})
            all_origins.append(row)
    require(all(sha(root/rel)==digest for rel,digest in hashes.items()), 'Original evidence changed while reading')
    output.mkdir(parents=True)
    for name, rows in [('groups',all_groups),('retention',all_curves),('origins',all_origins),('thresholds',thresholds)]:
        write_csv(output/f'{name}.csv', rows)
    audit = dict(status='PASS_READ_ONLY_ANALYSIS', horizons=[4,12], random_seed=seed, random_draws=draws,
                 standard_deviation_ddof=0, volatility='SD of 13 pre-origin observed DSCI values; ddof=0',
                 threshold='task-specific decision predictions only; q75 linear; high >= threshold',
                 test_truth_loaded_after_threshold=True,
                 large_change='absolute endpoint DSCI change >= 20; retrospective only',
                 error_units='MSE and MAE on the original training-standardized scale',
                 random_interval='Monte Carlo retention-reference quantiles, not confidence intervals',
                 small_group='origins < 20 is flagged descriptively; not a significance threshold',
                 source_commit='07f84c8400bb77622833d3088471bdc9c5dd0b51',
                 python=platform.python_version(), numpy=np.__version__, input_sha256=hashes,
                 interpretation='post-hoc exploration; overlapping windows are not independent samples')
    (output/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':audit['status'],'output':str(output),'test_origins':len(all_origins)},ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True, help='Original round-14 external evidence directory')
    parser.add_argument('--out', type=Path, default=HERE/'results')
    parser.add_argument('--random-draws', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=2026)
    args = parser.parse_args()
    try:
        require(args.random_draws > 0, '--random-draws must be positive')
        missing = [p for p in read_json(HERE/'reference_inputs.json')['files'] if not (args.data_root/p).is_file()]
        if missing:
            print(json.dumps({'status':'BLOCKED_MISSING_INPUTS','missing':missing},ensure_ascii=False,indent=2),file=sys.stderr)
            sys.exit(2)
        analyze(args.data_root.resolve(), args.out.resolve(), args.random_draws, args.seed)
    except (ValueError, OSError, KeyError) as error:
        print(json.dumps({'status':'FAIL_INPUT_OR_ANALYSIS','error':str(error)},ensure_ascii=False),file=sys.stderr)
        sys.exit(1)
