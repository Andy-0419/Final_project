"""Synthetic checks for masked metrics and undefined binary AUCs."""
import unittest
import numpy as np
from .pipeline import postprocess
from .validation_metrics import TASKS, evaluate


class ValidationMetricsTests(unittest.TestCase):
    def setUp(self):
        self.raw = {t:np.zeros((4,3 if t in ('engagement','valence') else 1),dtype=np.float32) for t in TASKS}
        self.labels = {t:np.array([0,0,1,1]) for t in TASKS}
        self.masks = {t:np.array([True,False,False,True]) for t in TASKS}

    def score(self):
        return evaluate(self.raw,postprocess(self.raw),self.labels,self.masks,np.ones(4,dtype=bool))

    def test_bce_uses_only_valid_rows(self):
        self.raw['question'][:,0] = [-4,0,1,5]
        result = self.score()
        expected = (np.logaddexp(0,-4)+np.logaddexp(0,5)-5)/2
        self.assertAlmostEqual(result['question_bce'],expected,places=12)
        self.assertEqual(result['question_valid_count'],2)
        self.assertEqual(result['question_auc_undefined_reason'],'')

    def test_single_class_auc_and_fixed_macro_classes(self):
        self.labels['termination'][:] = 0
        result = self.score()
        self.assertTrue(np.isnan(result['termination_auroc']))
        self.assertTrue(np.isnan(result['termination_pr_auc']))
        self.assertEqual(result['termination_auc_undefined_reason'],'only_negative_class')
        self.assertAlmostEqual(result['engagement_macro_f1'],2/9)

    def test_empty_head(self):
        self.masks['question'][:] = False
        result = self.score()
        self.assertEqual(result['question_auc_undefined_reason'],'no_valid_labels')
        self.assertTrue(np.isnan(result['question_bce']))


if __name__ == '__main__':
    unittest.main()
