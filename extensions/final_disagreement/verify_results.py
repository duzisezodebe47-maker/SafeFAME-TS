"""Independently recompute the new CSVs against the 24 pinned original inputs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-11)


def independent_score(predictions,scale):
    # For three models, population variance is the sum of pairwise squared differences / 9.
    a,b,c=(predictions[k] for k in ('Last','Ridge','DLinear'))
    return np.sqrt(((a-b)**2+(a-c)**2+(b-c)**2)/9).mean(axis=1)*scale


def verify(root,folder):
    if not folder.is_relative_to(HERE):
        raise ValueError('Verification output must remain inside this extension')
    registered=read_json(HERE/'reference_inputs.json')['files']
    before={rel:digest(root/rel) for rel in registered}
    assert before==registered,'original evidence does not match the source registry'
    origins=read_csv(folder/'origins.csv');groups=read_csv(folder/'groups.csv')
    curves=read_csv(folder/'retention.csv');thresholds=read_csv(folder/'thresholds.csv')
    audit=read_json(folder/'audit.json')
    assert audit['input_sha256']==registered
    rawrows=read_csv(root/'prepared/numeric.csv')
    raw=np.array([float(r['dsci']) for r in rawrows])
    checked_groups=checked_curves=0
    for h,n,nd in ((4,120,69),(12,112,61)):
        scaler=read_json(root/f'prepared/h{h}/scaler.json')
        mean,scale=scaler['mean'],scaler['std']
        meta=read_csv(root/f'prepared/h{h}/selection/metadata.csv')
        mask=np.array([r['segment']=='decision' for r in meta])
        with np.load(root/f'models/h{h}/selection_predictions.npz',allow_pickle=False) as p:
            decscore=independent_score(p,scale)[mask]
        assert len(decscore)==nd
        sorted_scores=sorted(map(float,decscore));position=(len(decscore)-1)*.75
        lower,upper=int(np.floor(position)),int(np.ceil(position))
        threshold=sorted_scores[lower]+(position-lower)*(sorted_scores[upper]-sorted_scores[lower])
        tr=next(r for r in thresholds if int(r['horizon'])==h)
        close(threshold,float(tr['threshold_dsci']))
        assert int(tr['decision_origins'])==nd and float(tr['quantile'])==.75 and tr['method']=='linear'
        records=[r for r in origins if int(r['horizon'])==h]
        with np.load(root/f'evaluation/h{h}/fixed_predictions.npz',allow_pickle=False) as p:
            ids=p['origins'];scores=independent_score(p,scale)
            truth=np.load(root/f'prepared/h{h}/test_truth.npy',allow_pickle=False)
            error={m:p[m]-truth for m in ('SelectedNumeric','DirectFusion')}
        assert len(records)==n and len(ids)==n
        assert [int(r['origin_index']) for r in records]==ids.tolist()
        volatility=np.array([np.std(raw[i-13:i],ddof=0) for i in ids])
        changes=np.abs(raw[ids+h-1]-raw[ids-1]);high=scores>=threshold;large=changes>=20
        close([float(r['disagreement_dsci']) for r in records],scores)
        close([float(r['volatility13_dsci']) for r in records],volatility)
        close([float(r['actual_abs_end_change_dsci']) for r in records],changes)
        assert [r['high_disagreement']=='True' for r in records]==high.tolist()
        assert [r['large_change']=='True' for r in records]==large.tolist()
        test_meta=read_csv(root/f'prepared/h{h}/test_features/metadata.csv')
        assert [(r['target_date'],r['target_end']) for r in records]==[(r['target_date'],r['target_end']) for r in test_meta]
        loss={m:{'mse':np.sum(e*e,axis=1)/h,'mae':np.sum(abs(e),axis=1)/h} for m,e in error.items()}
        for model in loss:
            for metric in ('mse','mae'):
                close([float(r[f'{model}_{metric}']) for r in records],loss[model][metric])
        for row in [r for r in groups if int(r['horizon'])==h]:
            keep=np.ones(n,dtype=bool)
            if row['disagreement_group']!='all':
                keep &= high if row['disagreement_group']=='high' else ~high
            if row['change_group']!='all':
                keep &= large if row['change_group']=='large' else ~large
            assert int(row['origins'])==int(keep.sum())
            assert (row['small_group']=='True')==(keep.sum()<20)
            for metric in ('mse','mae'):
                if keep.any():close(float(row[metric]),loss[row['model']][metric][keep].mean())
                else:assert row[metric]==''
            checked_groups+=1
        rng=np.random.default_rng(np.random.SeedSequence([audit['random_seed'],h]))
        orders=[rng.permutation(n) for _ in range(audit['random_draws'])]
        for row in [r for r in curves if int(r['horizon'])==h]:
            k=int(row['retained']);coverage=float(row['requested_coverage'])
            assert k==int(np.ceil(coverage*n-1e-10))
            close(float(row['actual_coverage']),k/n)
            values=loss[row['model']]
            for metric in ('mse','mae'):
                if row['method']=='random':
                    samples=np.array([values[metric][order[:k]].mean() for order in orders])
                    close(float(row[metric]),samples.mean())
                    close([float(row[metric+'_mc025']),float(row[metric+'_mc975'])],np.quantile(samples,[.025,.975],method='linear'))
                else:
                    ranking=scores if row['method']=='disagreement' else volatility
                    order=sorted(range(n),key=lambda i:(float(ranking[i]),int(ids[i])))
                    close(float(row[metric]),values[metric][order[:k]].mean())
            checked_curves+=1
        # Verify all three partitions reconstruct the original full-test averages.
        for model in loss:
            for partition in ('disagreement','change','cross'):
                rows=[r for r in groups if int(r['horizon'])==h and r['model']==model and
                      ((partition=='disagreement' and r['disagreement_group']!='all' and r['change_group']=='all') or
                       (partition=='change' and r['disagreement_group']=='all' and r['change_group']!='all') or
                       (partition=='cross' and r['disagreement_group']!='all' and r['change_group']!='all'))]
                assert sum(int(r['origins']) for r in rows)==n
                for metric in ('mse','mae'):
                    close(sum(int(r['origins'])*float(r[metric]) for r in rows if int(r['origins']))/n,loss[model][metric].mean())
    after={rel:digest(root/rel) for rel in registered}
    assert after==before
    result=dict(status='PASS_INDEPENDENT_RECOMPUTATION',original_files=24,test_origins=len(origins),
        group_rows=checked_groups,retention_rows=checked_curves,original_inputs_unchanged=True,
        threshold_check='decision q75 independently computed using pairwise-variance identity',
        metric_check='all grouped MSE/MAE and all retention rows independently recomputed',
        scope='numerical consistency, not statistical significance or prospective validation',
        input_sha256=before,output_sha256={name:digest(folder/name) for name in
        ('origins.csv','groups.csv','thresholds.csv','retention.csv','audit.json','retention.png','cross_groups.png')})
    destination=folder/'verification.json'
    if destination.exists():
        assert read_json(destination)==result,'Existing verification differs; refuse overwrite'
    else:
        destination.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if not isinstance(v,dict)},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,required=True)
    parser.add_argument('--results',type=Path,default=HERE/'results')
    args=parser.parse_args();verify(args.data_root.resolve(),args.results.resolve())
