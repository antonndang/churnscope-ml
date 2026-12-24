"""Optional Kaggle S4E1 training-only sensitivity study. Keep the primary run untouched."""
import argparse
import json
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from churnscope import FEATURES, TARGET, candidates, metrics, split, validate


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


def compare(base, extra):
    dev, test = split(base)
    clean, counts = filter_extra(base, extra)
    if clean.empty:
        raise ValueError(f'No extra rows passed the overlap checks: {counts}')
    report = {'overlap_audit': counts, 'warning': 'Synthetic source may encode information about reference data.'}
    for name, data in [('original', dev), ('with_synthetic', pd.concat([dev, clean], ignore_index=True))]:
        model = candidates()['Gradient boosting']
        model.fit(data[FEATURES], data[TARGET])
        scores = model.predict_proba(test[FEATURES])[:, 1]
        report[name] = {'train_rows': len(data), **metrics(test[TARGET], scores)}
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
    print(output.read_text())
