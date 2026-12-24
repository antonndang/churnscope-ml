import json
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from augment import compare, filter_extra
import churnscope as c
from dashboard import render
from stress import simulate


class ChurnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = simulate(600, 5)
        cls.limits = threadpool_limits(limits=1)

    @classmethod
    def tearDownClass(cls):
        cls.limits.restore_original_limits()

    def test_split(self):
        train, test = c.split(self.d)
        self.assertEqual(len(test), 120)
        self.assertFalse(set(train.CustomerId) & set(test.CustomerId))
        self.assertAlmostEqual(train.Exited.mean(), test.Exited.mean(), delta=.01)
        self.assertTrue(test.equals(c.split(self.d)[1]))

    def test_reject_leakage(self):
        for cols in [['CustomerId'], c.FEATURES]:
            bad = self.d.copy()
            bad.loc[1, cols] = bad.loc[0, cols]
            with self.assertRaises(ValueError):
                c.split(bad)

    def test_contract(self):
        for col, value in [('Age', 0), ('Exited', 2), ('CreditScore', np.inf), ('Gender', None)]:
            bad = self.d.copy()
            bad[col] = value
            with self.assertRaises(ValueError):
                c.split(bad)
        with self.assertRaises(ValueError):
            c.split(self.d.drop(columns=['Age']))

    def test_feature_safety(self):
        data = self.d.assign(Surname='secret', RowNumber=2, EstimatedSalary=0)
        features = c.engineer(data)
        self.assertFalse({'Surname', 'CustomerId', 'RowNumber', c.TARGET} & set(features))
        self.assertTrue(np.isfinite(features.select_dtypes('number')).all().all())

    def test_train_only_scaling_and_unseen_category(self):
        dev, test = c.split(self.d)
        model = c.candidates()['Logistic regression'].fit(dev[c.FEATURES], dev.Exited)
        scaler = model.steps[1][1].named_transformers_['scale']
        self.assertAlmostEqual(scaler.mean_[0], dev.CreditScore.mean())
        self.assertTrue(np.isfinite(model.predict_proba(test.assign(Geography='Unknown'))).all())

    def test_threshold_and_counts(self):
        y = np.array([0, 1, 1, 0])
        scores = np.array([.1, .3, .9, .2])
        cutoff = c.choose_threshold(y, scores)
        self.assertEqual(cutoff, .3)
        self.assertEqual(c.operating_point(y, scores, cutoff)['f1'], 1)
        self.assertEqual(c.capacity(y, scores, 50)['lift'], 2)
        self.assertEqual(c.capacity(y, scores, 25)['found'], 1)

    def test_synthetic_overlap_filter(self):
        new = simulate(100, 203).assign(CustomerId=lambda x: x.CustomerId + 5000)
        extra = pd.concat([self.d.iloc[:3], self.d.iloc[3:4].assign(CustomerId=9999), new],
                          ignore_index=True)
        kept, counts = filter_extra(self.d, extra)
        self.assertEqual(counts['existing_id'], 3)
        self.assertEqual(counts['matched_profile'], 1)
        self.assertEqual(len(kept), 100)
        result = compare(self.d, extra, n_boot=10)
        self.assertEqual(result['with_synthetic']['train_rows'], 580)
        self.assertEqual(result['original']['train_rows'], 480)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            model = c.candidates()['Logistic regression'].fit(self.d[c.FEATURES], self.d.Exited)
            joblib.dump(dict(model=model, threshold=.4), out / 'model.joblib')
            data = out / 'input.csv'
            self.d[c.FEATURES].to_csv(data, index=False)
            c.score(data, out)
            result = pd.read_csv(out / 'scores.csv')
            self.assertEqual(list(result), ['row_offset', 'score', 'flag'])
            np.testing.assert_allclose(result.score, model.predict_proba(self.d[c.FEATURES])[:, 1])

    def test_published_results(self):
        m = json.loads(Path('reports/metrics.json').read_text())
        self.assertEqual(m['winner'], max(m['cv'], key=lambda k: m['cv'][k]['ap']))
        self.assertEqual(m['development'] + m['held_out'], m['n'])
        for key in ['point', 'default']:
            p = m[key]
            self.assertEqual(p['tp'] + p['fn'], m['test_exits'])
            self.assertEqual(sum(p[k] for k in ['tp', 'fp', 'fn', 'tn']), m['held_out'])
        comparison = json.loads(Path('reports/augmentation.json').read_text())
        self.assertEqual(render(m, comparison), Path('reports/index.html').read_text())
        self.assertIn('13,415', render(m, comparison))
        self.assertNotIn('CustomerId', render(m))


if __name__ == '__main__':
    unittest.main()
