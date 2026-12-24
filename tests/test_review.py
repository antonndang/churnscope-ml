import json
from pathlib import Path
import unittest

import numpy as np

from augment import paired_intervals
from review import error_costs, fpr_gap, minimum_capacity


class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(Path('reports/metrics.json').read_text())

    def test_minimum_review_budget(self):
        self.assertEqual(minimum_capacity(self.data, .60)['reviewed'], 400)
        exact = self.data['capacity'][1]['recall']
        self.assertEqual(minimum_capacity(self.data, exact)['reviewed'], 200)
        self.assertIsNone(minimum_capacity(self.data, 1))
        for target in [0, -1, 1.01, np.nan]:
            with self.assertRaises(ValueError):
                minimum_capacity(self.data, target)

    def test_cost_sensitivity(self):
        self.assertEqual(error_costs(self.data, 1, 3), {'default': 676, 'point': 595})
        self.assertEqual(error_costs(self.data, 0, 0), {'default': 0, 'point': 0})
        for val in [-1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                error_costs(self.data, val, 3)

    def test_gap_within_a_field(self):
        result = fpr_gap(self.data, 'Geography')
        self.assertEqual((result['high'], result['low']), ('Germany', 'Spain'))
        self.assertAlmostEqual(result['gap'], 60 / 353 - 26 / 394)
        self.assertLess(fpr_gap(self.data, 'Gender')['gap'], result['gap'])
        with self.assertRaises(ValueError):
            fpr_gap(self.data, 'Region')

    def test_paired_resampling(self):
        actual = np.arange(30) % 2
        pred = np.linspace(.02, .98, len(actual))
        bounds = paired_intervals(actual, pred, pred.copy(), 15)
        self.assertEqual(bounds['ap'], [0.0, 0.0])
        self.assertEqual(bounds['auc'], [0.0, 0.0])

    def test_comparison_integrity(self):
        result = json.loads(Path('reports/augmentation.json').read_text())
        audit = result['overlap_audit']
        self.assertEqual(audit['input_rows'], sum(audit[k] for k in
                         ['existing_id', 'repeated', 'matched_profile', 'kept']))
        self.assertEqual(result['original']['train_rows'], self.data['development'])
        self.assertEqual(result['with_synthetic']['train_rows'], self.data['development'] + audit['kept'])
        self.assertEqual(result['test_rows'], self.data['held_out'])
        for metric in ['ap', 'auc', 'brier']:
            self.assertAlmostEqual(result['original'][metric], self.data['test'][metric])
            self.assertAlmostEqual(result['delta'][metric],
                                   result['with_synthetic'][metric] - result['original'][metric])
