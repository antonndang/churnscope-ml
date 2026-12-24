"""Kaggle S4E1 augmentation study with a fixed original holdout. Keep the primary run untouched."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from churnscope import FEATURES, SEED, TARGET, candidates, capacity, metrics, split, validate


def filter_extra(base, extra):
    validate(base, reference=True)
    validate(extra)
    if 'CustomerId' not in extra or extra.CustomerId.isna().any():
        raise ValueError('Extra rows must include CustomerId for overlap checks')
    # Remove every matching ID before deduplicating the synthetic source.
    keep = ~extra.CustomerId.isin(base.CustomerId)
    new = extra.loc[keep].copy()
    duplicate = new.duplicated('CustomerId') | new.duplicated(FEATURES, keep=False)
    new = new.loc[~duplicate]
    overlap = pd.MultiIndex.from_frame(new[FEATURES]).isin(pd.MultiIndex.from_frame(base[FEATURES]))
    valid = new.loc[~overlap, FEATURES + [TARGET]]
    counts = dict(input_rows=len(extra), existing_id=int((~keep).sum()),
                  repeated=int(duplicate.sum()), matched_profile=int(overlap.sum()), kept=len(valid))
    return valid, counts


def paired_intervals(y, original, extended, n_boot=500):
    # Keep paired predictions together when drawing a new test sample.
    rng = np.random.default_rng(SEED)
    changes = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if np.unique(y[idx]).size < 2:
            continue
        left = metrics(y[idx], original[idx])
        right = metrics(y[idx], extended[idx])
        changes.append({key: right[key] - left[key] for key in left})
    return {key: np.percentile([d[key] for d in changes], [2.5, 97.5]).tolist()
            for key in ('ap', 'auc', 'brier')}


def compare(base, extra, n_boot=500):
    dev, test = split(base)
    clean, counts = filter_extra(base, extra)
    if clean.empty:
        raise ValueError(f'No extra rows passed the overlap checks: {counts}')
    report = {'overlap_audit': counts, 'warning': 'Synthetic source may encode information about reference data.'}
    y = test[TARGET].to_numpy()
    predictions = {}
    for name, data in [('original', dev), ('with_synthetic', pd.concat([dev, clean], ignore_index=True))]:
        model = candidates()['Gradient boosting']
        model.fit(data[FEATURES], data[TARGET])
        scores = model.predict_proba(test[FEATURES])[:, 1]
        predictions[name] = scores
        report[name] = dict(train_rows=len(data), top_10=capacity(y, scores, 10), **metrics(y, scores))
    report['test_rows'] = len(test)
    report['delta'] = {key: report['with_synthetic'][key] - report['original'][key]
                       for key in ('ap', 'auc', 'brier')}
    report['bootstrap_repeats'] = n_boot
    report['delta_ci95'] = paired_intervals(y, predictions['original'], predictions['with_synthetic'], n_boot)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data/Churn_Modelling.csv')
    parser.add_argument('--extra', default='data/s4e1/train.csv')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        results = compare(pd.read_csv(args.data), pd.read_csv(args.extra))
    output = Path('artifacts/augmentation.json')
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + '\n')
    reference = output.with_name('metrics.json')
    if reference.exists():
        from dashboard import render
        m = json.loads(reference.read_text())
        if (m['winner'] == 'Gradient boosting' and m['held_out'] == results['test_rows']
                and all(np.isclose(m['test'][k], results['original'][k]) for k in ('auc', 'ap', 'brier'))):
            output.with_name('index.html').write_text(render(m, results), encoding='utf-8')
    print(output.read_text())
