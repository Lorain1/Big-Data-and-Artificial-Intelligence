"""Leak-free, fixed-configuration baselines. No test predictions or submission export."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import platform
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261027
REF = dict(MAE=1.104245, MAPE=1.127963, WSMAPE=39.065748)
EPS = 1e-8  # PPT specifies epsilon but does not give a numeric value.
FIELDS = ['open', 'high', 'low', 'close', 'midpoint']
INPUTS = [f'day{d}_{f}' for d in range(1, 10) for f in FIELDS]
TARGETS = ['target_low', 'target_high', 'target_midpoint']


def competition_score(mae, mape, picp, ws):
    # EPS guards only the otherwise undefined zero-error denominator case.
    if picp < 90:
        return 0.0
    return 100*(REF['MAE']/max(mae, EPS))**.35*(REF['MAPE']/max(mape, EPS))**.15*(min(picp, 95)/95)**.35*(REF['WSMAPE']/max(ws, EPS))**.15


def metrics(y, pred):
    """PPT slide 2: percentage metrics use percentage points, not fractions."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    assert y.shape == pred.shape and y.ndim == 2 and y.shape[1] == 2
    assert np.isfinite(y).all() and np.isfinite(pred).all()
    assert (y[:, 1] >= y[:, 0]).all() and (pred[:, 1] >= pred[:, 0]).all()
    m, pm = y.mean(axis=1), pred.mean(axis=1)
    w, pw = y[:, 1] - y[:, 0], pred[:, 1] - pred[:, 0]
    mae = np.abs(m-pm).mean()
    mape = 100*np.mean(np.abs((m-pm)/m))
    picp = 100*np.mean((pred[:, 0] <= y[:, 0]) & (pred[:, 1] >= y[:, 1]))
    ws = 100*np.mean(2*np.abs(pw-w)/(pw+w+EPS))
    score = competition_score(mae, mape, picp, ws)
    return dict(MAE=mae, MAPE=mape, PICP=picp, WSMAPE=ws, Score=score)


def quantile_multiplier(scores, coverage=.95):
    """Split conformal order statistic; no interpolation or validation labels."""
    scores = np.asarray(scores)
    k = int(np.ceil((len(scores)+1)*coverage))
    if k > len(scores):
        raise ValueError('Calibration set too small for finite conformal interval')
    return float(np.sort(scores)[k-1]), k


def features(df):
    """Only within-row days 1..9; no IDs, targets, test statistics or dates."""
    a = df[INPUTS].to_numpy().reshape(-1, 9, 5)
    o, h, l, c, m = [a[:, :, i] for i in range(5)]
    anchor = c[:, -1]
    f = {f'rel_d{d+1}_{name}': a[:, d, j]/anchor-1
         for d in range(9) for j, name in enumerate(FIELDS)}
    ret = c[:, 1:]/c[:, :-1]-1
    for j in range(8):
        f[f'return_{j+2}'] = ret[:, j]
        f[f'gap_{j+2}'] = o[:, j+1]/c[:, j]-1
    for j in range(9):
        f[f'range_{j+1}'] = (h[:, j]-l[:, j])/c[:, j]
        f[f'body_{j+1}'] = (c[:, j]-o[:, j])/o[:, j]
    for n in (3, 5, 8):
        f[f'return_mean_{n}'] = ret[:, -n:].mean(axis=1)
        f[f'return_std_{n}'] = ret[:, -n:].std(axis=1)
        f[f'range_mean_{n}'] = ((h-l)/c)[:, -n:].mean(axis=1)
        f[f'close_mean_{n}'] = c[:, -n:].mean(axis=1)/anchor-1
    x = pd.DataFrame(f, index=df.index)
    assert np.isfinite(x.to_numpy()).all()
    return x


def simple_parameters(df):
    c = df[[f'day{d}_close' for d in range(1, 10)]].to_numpy()
    h = df[[f'day{d}_high' for d in range(1, 10)]].to_numpy()
    l = df[[f'day{d}_low' for d in range(1, 10)]].to_numpy()
    tr = np.maximum(h[:, 1:]-l[:, 1:], np.maximum(abs(h[:, 1:]-c[:, :-1]), abs(l[:, 1:]-c[:, :-1])))
    return c[:, -1], np.maximum(tr[:, -5:].mean(axis=1)/2, EPS)


def self_checks():
    y = np.array([[9., 11.], [19., 21.]])
    p = np.array([[8., 12.], [18., 20.]])
    m = metrics(y, p)
    assert np.isclose(m['MAE'], .5) and np.isclose(m['MAPE'], 2.5)
    assert m['PICP'] == 50 and np.isclose(m['WSMAPE'], 100/3)
    assert m['Score'] == 0
    y = np.tile([9., 11.], (100, 1))
    p = np.tile([8., 13.], (100, 1)); p[:11] = [10., 13.]
    assert metrics(y, p)['Score'] == 0  # 89% fails, 90% passes.
    p[10] = [8., 13.]
    assert metrics(y, p)['PICP'] == 90 and metrics(y, p)['Score'] > 0
    q, k = quantile_multiplier(np.arange(1, 101))
    assert k == 96 and q == 96
    assert competition_score(REF['MAE'], REF['MAPE'], 89.999, REF['WSMAPE']) == 0
    assert np.isclose(competition_score(REF['MAE'], REF['MAPE'], 90, REF['WSMAPE']), 100*(90/95)**.35)
    assert np.isclose(competition_score(REF['MAE'], REF['MAPE'], 95, REF['WSMAPE']), 100)
    assert np.isclose(competition_score(REF['MAE'], REF['MAPE'], 100, REF['WSMAPE']), 100)


def run(data_dir, out):
    self_checks()
    out.mkdir(parents=True, exist_ok=True)
    archive = data_dir/'student_release.zip'
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            raw = {n: z.read('student_release/'+n) for n in ['train.csv', 'test.csv', 'sample_submission.csv', 'metadata.json']}
    else:
        direct = data_dir/'student_release' if (data_dir/'student_release').exists() else data_dir
        raw = {n: (direct/n).read_bytes() for n in ['train.csv', 'test.csv', 'sample_submission.csv', 'metadata.json']}
    train, test, sample = [pd.read_csv(io.BytesIO(raw[n])) for n in ['train.csv', 'test.csv', 'sample_submission.csv']]
    meta = json.loads(raw['metadata.json'])
    assert list(train.columns) == ['sample_id']+INPUTS+TARGETS
    assert list(test.columns) == ['sample_id']+INPUTS
    assert list(sample.columns) == ['sample_id', 'pred_low', 'pred_high']
    assert len(train) == meta['train_samples'] and len(test) == meta['test_samples']
    assert sample.sample_id.equals(test.sample_id)
    assert not meta['date_columns_present'] and not meta['test_labels_released']
    audit = {'metadata': meta, 'datasets': {}, 'input_sha256': {n: hashlib.sha256(b).hexdigest() for n,b in raw.items()}}
    for name, df in [('train', train), ('test', test)]:
        numeric = df.drop(columns='sample_id').to_numpy()
        assert df.sample_id.is_unique and np.isfinite(numeric).all() and (numeric > 0).all()
        assert df[INPUTS].duplicated().sum() == 0
        for d in range(1, 10):
            assert (df[f'day{d}_high'] >= df[[f'day{d}_open', f'day{d}_close', f'day{d}_low']].max(axis=1)).all()
            assert (df[f'day{d}_low'] <= df[[f'day{d}_open', f'day{d}_close']].min(axis=1)).all()
            assert np.allclose(df[f'day{d}_midpoint'], (df[f'day{d}_low']+df[f'day{d}_high'])/2, atol=1e-6, rtol=0)
        audit['datasets'][name] = {'shape': list(df.shape), 'columns': df.columns.tolist(), 'missing': int(df.isna().sum().sum()), 'duplicate_features': int(df[INPUTS].duplicated().sum()), 'min': float(numeric.min()), 'max': float(numeric.max())}
    overlap = pd.merge(train[INPUTS], test[INPUTS], on=INPUTS).shape[0]
    assert overlap == 0
    audit['train_test_exact_feature_overlap'] = overlap
    audit['target_midpoint_max_rounding_error'] = float(abs(train.target_midpoint-(train.target_low+train.target_high)/2).max())
    assert audit['target_midpoint_max_rounding_error'] < 1e-6
    y = train[['target_low', 'target_high']].to_numpy()
    assert (y[:, 1] > y[:, 0]).all()
    x = features(train)
    audit['feature_count'] = x.shape[1]
    (out/'feature_names.json').write_text(json.dumps(x.columns.tolist(), indent=2), encoding='utf-8')
    rows, predictions, memberships = [], [], []
    for fold, (outer, val) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(train), 1):
        fit, cal = train_test_split(outer, test_size=.25, random_state=SEED+fold, shuffle=True)
        assert not (set(fit)&set(cal) or set(fit)&set(val) or set(cal)&set(val))
        for role, inds in [('fit',fit), ('calibration',cal), ('validation',val)]:
            memberships.extend({'fold':fold, 'row_index':int(i), 'sample_id':train.iloc[i].sample_id, 'role':role} for i in inds)
        anchor = train.day9_close.to_numpy()
        target = np.column_stack([y.mean(axis=1)/anchor-1, np.log((y[:, 1]-y[:, 0])/2/anchor)])
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10., solver='svd'))
        ridge.fit(x.iloc[fit], target[fit])
        for name in ['simple', 'ridge']:
            if name == 'simple':
                cm, ch = simple_parameters(train.iloc[cal]); vm, vh = simple_parameters(train.iloc[val])
            else:
                cp, vp = ridge.predict(x.iloc[cal]), ridge.predict(x.iloc[val])
                cm, ch = anchor[cal]*(1+cp[:,0]), anchor[cal]*np.exp(cp[:,1])
                vm, vh = anchor[val]*(1+vp[:,0]), anchor[val]*np.exp(vp[:,1])
            # Exact multiplier needed to enclose both true endpoints.
            scores = (abs(y[cal].mean(axis=1)-cm)+(y[cal,1]-y[cal,0])/2)/ch
            q, order = quantile_multiplier(scores)
            pred = np.column_stack([vm-q*vh, vm+q*vh])
            result = metrics(y[val], pred)
            rows.append(dict(model=name, fold=fold, n_fit=len(fit), n_calibration=len(cal), n_validation=len(val), multiplier=q, quantile_order=order, **result))
            predictions.extend(dict(model=name, fold=fold, row_index=int(i), sample_id=train.iloc[i].sample_id, true_low=y[i,0], true_high=y[i,1], pred_low=p[0], pred_high=p[1]) for i,p in zip(val,pred))
    folds, oof = pd.DataFrame(rows), pd.DataFrame(predictions)
    summary = []
    for name, group in oof.groupby('model'):
        group = group.sort_values('row_index')
        assert len(group) == len(train) and group.row_index.is_unique
        summary.append(dict(model=name, aggregation='pooled_oof', **metrics(group[['true_low','true_high']], group[['pred_low','pred_high']])))
        for agg in ['mean', 'std', 'min', 'max']:
            summary.append(dict(model=name, aggregation='fold_'+agg, **getattr(folds.loc[folds.model==name, ['MAE','MAPE','PICP','WSMAPE','Score']],agg)().to_dict()))
    summary = pd.DataFrame(summary)
    folds.to_csv(out/'fold_metrics.csv', index=False)
    summary.to_csv(out/'model_comparison.csv', index=False)
    oof.to_csv(out/'train_oof_predictions.csv', index=False)
    pd.DataFrame(memberships).to_csv(out/'split_membership.csv', index=False)
    (out/'data_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    config = dict(seed=SEED, outer_folds=5, calibration_fraction=.25, coverage=.95, ridge_alpha=10., epsilon=EPS, refs=REF, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, refit_after_calibration=False, test_predictions_created=False)
    (out/'run_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    ppt = next((p for p in data_dir.glob('*.pptx') if not p.name.startswith('~$')), None)
    if ppt:
        with zipfile.ZipFile(ppt) as z:
            texts = [' '.join(ET.fromstring(z.read(n)).itertext()) for n in sorted(z.namelist()) if n.startswith('ppt/slides/slide') and n.endswith('.xml')]
        (out/'ppt_scoring_source.txt').write_text('\n\n'.join(texts), encoding='utf-8')
    print(folds.to_string(index=False))
    print('\n'+summary.to_string(index=False))
    print('Metric tests, schema checks, split isolation and OOF completeness: PASS')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=Path(__file__).resolve().parent.parent)
    p.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent/'results')
    args = p.parse_args()
    run(args.data_dir, args.output_dir)
