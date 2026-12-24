"""ChurnScope: rank bank exits with a fixed, auditable evaluation protocol."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

SEED = 42
NUM = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard',
       'IsActiveMember', 'EstimatedSalary']
CAT = ['Geography', 'Gender']
FEATURES = NUM + CAT
TARGET = 'Exited'


def validate(frame, *, labeled=True, reference=False):
    """Fail early on an incompatible file. Ignore unrelated fields by allowlist."""
    required = FEATURES + ([TARGET] if labeled else []) + (['CustomerId'] if reference else [])
    missing = sorted(set(required) - set(frame))
    if missing or frame.empty:
        raise ValueError(f'Empty table or missing fields: {missing}')
    if frame[required].isna().any().any():
        raise ValueError('Missing values in required fields')
    if not all(pd.api.types.is_numeric_dtype(frame[c]) for c in NUM):
        raise ValueError('Expected numeric model inputs')
    if not np.isfinite(frame[NUM]).all().all():
        raise ValueError('Non-finite numeric input')
    if (frame.Age <= 0).any() or (frame.NumOfProducts < 1).any() or (frame.Tenure < 0).any():
        raise ValueError('Invalid age, product count or tenure')
    for col in ['HasCrCard', 'IsActiveMember'] + ([TARGET] if labeled else []):
        if not frame[col].isin([0, 1]).all():
            raise ValueError(f'{col} must contain only 0 and 1')
    if reference:
        if frame.CustomerId.duplicated().any() or frame.duplicated(FEATURES).any():
            raise ValueError('Repeated customer or profile. Resolve duplicates before splitting.')
        if frame[TARGET].nunique() != 2 or frame[TARGET].value_counts().min() < 10:
            raise ValueError('At least ten examples per class required')


def engineer(frame):
    """Encode the non-monotonic product effect and avoid division by zero."""
    x = frame[FEATURES].copy()
    x['ZeroBalance'] = (x.Balance == 0).astype(int)
    x['TenureFraction'] = x.Tenure / x.Age
    x['Products'] = x.NumOfProducts.astype(int).astype(str)
    return x


def pipeline(model):
    prep = ColumnTransformer([
        ('scale', StandardScaler(), NUM + ['ZeroBalance', 'TenureFraction']),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT + ['Products'])
    ])
    return make_pipeline(FunctionTransformer(engineer), prep, model)


def candidates():
    return {
        'Logistic regression': pipeline(LogisticRegression(max_iter=1000)),
        'Random forest': pipeline(RandomForestClassifier(
            n_estimators=250, min_samples_leaf=4, random_state=SEED, n_jobs=1)),
        'Neural network': pipeline(MLPClassifier(
            hidden_layer_sizes=(48, 24), early_stopping=True, n_iter_no_change=15,
            max_iter=250, alpha=0.02, random_state=SEED)),
        'Gradient boosting': pipeline(HistGradientBoostingClassifier(
            max_iter=145, learning_rate=0.06, max_leaf_nodes=10, min_samples_leaf=30,
            l2_regularization=2, early_stopping=False, random_state=SEED))
    }


def split(frame):
    validate(frame, reference=True)
    return train_test_split(frame, test_size=0.2, stratify=frame[TARGET], random_state=SEED)


def choose_threshold(y, scores):
    p, r, cutoffs = precision_recall_curve(y, scores)
    f1 = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(cutoffs[np.argmax(f1)])


def metrics(y, scores):
    return {'ap': float(average_precision_score(y, scores)),
            'auc': float(roc_auc_score(y, scores)), 'brier': float(brier_score_loss(y, scores))}


def operating_point(y, scores, threshold):
    tn, fp, fn, tp = map(int, confusion_matrix(y, scores >= threshold, labels=[0, 1]).ravel())
    return dict(threshold=threshold, tn=tn, fp=fp, fn=fn, tp=tp,
                precision=tp / max(1, tp + fp), recall=tp / max(1, tp + fn),
                f1=2 * tp / max(1, 2 * tp + fn + fp), accuracy=(tn + tp) / len(y))


def capacity(y, scores, pct):
    y = np.asarray(y)
    k = max(1, int(np.ceil(len(y) * pct / 100)))
    found = int(y[np.argsort(-np.asarray(scores), kind='stable')[:k]].sum())
    return dict(pct=pct, reviewed=k, found=found, precision=found / k,
                recall=found / max(1, int(y.sum())), lift=found / k / max(1e-12, float(y.mean())))


def intervals(y, scores, repeats=500):
    """Paired row bootstrap of the fixed test scores, without retraining."""
    rng = np.random.default_rng(SEED)
    values = []
    for _ in range(repeats):
        idx = rng.integers(0, len(y), len(y))
        if np.unique(y[idx]).size == 2:
            values.append(metrics(y[idx], scores[idx]))
    return {key: np.percentile([row[key] for row in values], [2.5, 97.5]).tolist()
            for key in ('ap', 'auc')}


def audit(test, scores, threshold):
    rows = []
    for key in CAT:
        for group, indices in test.groupby(key).indices.items():
            y = test[TARGET].to_numpy()[indices]
            if len(y) < 50:
                continue
            point = operating_point(y, scores[indices], threshold)
            rows.append(dict(field=key, group=str(group), n=len(y), exits=int(y.sum()),
                             recall=point['recall'], precision=point['precision'],
                             fpr=point['fp'] / max(1, point['tn'] + point['fp'])))
    return rows


def evaluate(frame):
    dev, test = split(frame)
    x, y = dev[FEATURES], dev[TARGET].to_numpy()
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = candidates()
    predictions, cv = {}, {}
    for name, model in models.items():
        probs = cross_val_predict(model, x, y, cv=folds, method='predict_proba')[:, 1]
        predictions[name] = probs
        cv[name] = metrics(y, probs)
    winner = max(cv, key=lambda name: cv[name]['ap'])
    threshold = choose_threshold(y, predictions[winner])
    selected = models[winner].fit(x, y)
    xt, yt = test[FEATURES], test[TARGET].to_numpy()
    scores = selected.predict_proba(xt)[:, 1]
    importance = permutation_importance(selected, xt, yt, n_repeats=8,
                                        scoring='average_precision', random_state=SEED)
    drops = dict(zip(FEATURES, importance.importances_mean.tolist()))
    summary = dict(seed=SEED, n=len(frame), positives=int(frame[TARGET].sum()),
                   development=len(dev), held_out=len(test), test_exits=int(yt.sum()),
                   cv=cv, winner=winner, test=metrics(yt, scores), ci95=intervals(yt, scores),
                   point=operating_point(yt, scores, threshold),
                   default=operating_point(yt, scores, 0.5),
                   capacity=[capacity(yt, scores, pct) for pct in range(5, 51, 5)],
                   segments=audit(test, scores, threshold),
                   ap_drop=dict(sorted(drops.items(), key=lambda kv: -kv[1])))
    return summary, selected


def train(data, output):
    from dashboard import render
    frame = pd.read_csv(data)
    with threadpool_limits(limits=1):
        results, model = evaluate(frame)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    (output / 'index.html').write_text(render(results), encoding='utf-8')
    joblib.dump({'model': model, 'threshold': results['point']['threshold']}, output / 'model.joblib')
    print(results['winner'], results['test'])
    print('Open', output / 'index.html')
    return results


def score(data, output):
    # Never load an untrusted joblib file. Use your own training directory.
    bundle = joblib.load(output / 'model.joblib')
    frame = pd.read_csv(data)
    validate(frame, labeled=False)
    with threadpool_limits(limits=1):
        p = bundle['model'].predict_proba(frame[FEATURES])[:, 1]
    pd.DataFrame({'row_offset': np.arange(len(p)), 'score': p,
                  'flag': (p >= bundle['threshold']).astype(int)}).to_csv(
        output / 'scores.csv', index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'score'])
    parser.add_argument('--data', type=Path, default=Path('data/Churn_Modelling.csv'))
    parser.add_argument('--out', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    (train if args.command == 'train' else score)(args.data, args.out)


if __name__ == '__main__':
    # Give saved pipelines a stable import path for feature engineering.
    import churnscope
    churnscope.main()
