"""Run with python -m unittest predictor.test_dataset_diagnostics."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from .dataset_diagnostics import TASKS, run_dataset_diagnostics


def row(dataset='a', split='train', turn='1'):
    return dict(dataset=dataset, source_dataset=dataset, conv_id='shared', turn_id=turn,
                split=split, context=[{'role': 'user', 'text': 'hello'}], current_user='hello',
                next_user='reply', targets=[dict(name=t, value=0, mask=True) for t in TASKS])


class DatasetDiagnosticsTest(unittest.TestCase):
    def diagnose(self, rows):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'rows.jsonl'
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
            report = run_dataset_diagnostics(path, directory)
            self.assertEqual(len(list(Path(directory).glob('*.csv'))), 3)
            self.assertEqual(json.loads((Path(directory) / 'dataset_diagnostics.json').read_text(encoding='utf-8')), report)
            return report

    def test_masks_statistics_and_empty_groups(self):
        rows = [row(turn=str(i)) for i in range(3)]
        rows[0]['targets'][0]['value'] = -2
        rows[1]['targets'][0]['value'] = 2
        rows[2]['targets'][0].update(value=1000, mask=False)
        before = copy.deepcopy(rows)
        report = self.diagnose(rows)
        stats = next(s for s in report['task_label_distribution']
                     if s['dataset'] == 'a' and s['split'] == 'train' and s['task'] == 'expansion')
        self.assertEqual((stats['valid_count'], stats['masked_count'], stats['mean'], stats['std']), (2, 1, 0., 2.))
        self.assertEqual(stats['q50'], 0.)
        empty = next(s for s in report['task_label_distribution']
                     if s['dataset'] == 'a' and s['split'] == 'val')
        self.assertEqual(empty['valid_count'], 0)
        self.assertIsNone(empty['mean'])
        self.assertEqual(rows, before)

    def test_integrity_and_dataset_qualified_conversations(self):
        first = row()
        other_dataset = row('b', 'test')
        self.assertEqual(self.diagnose([first, other_dataset])['data_integrity']['issues'], {})
        bad = row(split='val', turn='2')
        bad['context'] = []
        bad['next_user'] = None
        bad['targets'][3]['value'] = 1.5
        report = self.diagnose([first, first, bad])
        issues = report['data_integrity']['issues']
        for code in ('duplicate_sample_key', 'conversation_split_overlap',
                     'context_current_user_mismatch', 'termination_next_user_mismatch', 'invalid_label_value'):
            self.assertIn(code, issues)
        self.assertEqual(issues['duplicate_sample_key']['count'], 1)

    def test_empty_file_and_invalid_targets(self):
        self.assertEqual(self.diagnose([])['total_records'], 0)
        bad = row()
        bad['targets'] = []
        report = self.diagnose([bad])
        self.assertEqual(report['data_integrity']['issues']['missing_target']['count'], 5)


    def test_training_batch_unchanged(self):
        import numpy as np
        from .data import ReactionBatch, sample_key
        rows = [row()]
        embeddings = {sample_key(rows[0]): np.asarray([1., 2.], dtype=np.float32)}
        before = ReactionBatch(rows, embeddings)[0]
        self.diagnose(rows)
        after = ReactionBatch(rows, embeddings)[0]
        for first, second in zip(before, after):
            self.assertEqual(set(first), set(second))
            for name in first:
                np.testing.assert_array_equal(first[name], second[name])
        self.assertEqual(set(after[0]), {'context'})


if __name__ == '__main__':
    unittest.main()
