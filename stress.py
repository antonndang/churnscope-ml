"""Repeatable simulation for public CI. Does the ranker depend on activity data?"""
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from churnscope import FEATURES, TARGET, candidates, metrics, split


def simulate(n, seed):
    rng = np.random.default_rng(seed)
    table = pd.DataFrame(dict(
        CustomerId=np.arange(n), Age=rng.integers(18, 80, n), CreditScore=rng.integers(350, 851, n),
        Tenure=rng.integers(0, 11, n), Balance=rng.uniform(0, 200000, n),
        NumOfProducts=rng.choice([1, 2, 3, 4], n, p=[.48, .46, .05, .01]),
        HasCrCard=rng.binomial(1, .7, n), IsActiveMember=rng.binomial(1, .5, n),
        EstimatedSalary=rng.uniform(0, 200000, n), Geography=rng.choice(['A', 'B', 'C'], n),
        Gender=rng.choice(['X', 'Y'], n)))
    logit = (-1 + .045 * (table.Age - 40) - 1.6 * table.IsActiveMember
             + 1.8 * (table.NumOfProducts > 2) - .7 * (table.NumOfProducts == 2))
    table[TARGET] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    return table


def run(seed):
    train, test = split(simulate(4000, seed))
    model = candidates()['Gradient boosting']
    model.fit(train[FEATURES], train[TARGET])
    perturbed = test[FEATURES].copy()
    perturbed['IsActiveMember'] = np.random.default_rng(seed + 1).permutation(test.IsActiveMember)
    clean = metrics(test[TARGET], model.predict_proba(test[FEATURES])[:, 1])
    shuffled = metrics(test[TARGET], model.predict_proba(perturbed)[:, 1])
    if clean['auc'] < .60:
        raise RuntimeError('Synthetic ranking check failed')
    return dict(scenario='Synthetic simulation only. Shuffle the activity flag on the same test rows.',
                seed=seed, train_size=len(train), test_size=len(test), clean=clean, shuffled=shuffled,
                ap_loss=clean['ap'] - shuffled['ap'])


if __name__ == '__main__':
    seed = int(datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%Y%m%d'))
    with threadpool_limits(limits=1):
        result = run(seed)
    out = Path('artifacts/stress.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(out.read_text())
