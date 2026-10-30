"""python -m unittest dataset.check.test_normalize_reaction_splits"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from dataset.check.normalize_reaction_splits import normalize_dataset, verify_normalized_dataset
from dataset.reaction.split_policy import normalize_record_split, normalize_split


def record(split, conv, dataset='emowoz'):
    return dict(dataset=dataset, source_dataset='multiwoz', conv_id=conv, turn_id='2',
                split=split, metadata={'emotion_label': 0}, current_user='hello',
                targets=[{'name': 'engagement', 'mask': False, 'value': None}])


class NormalizeReactionSplitsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'input.jsonl'
        self.output = self.root / 'output.jsonl'
        self.mapping = self.root / 'data-split.json'
        self.mapping.write_text(json.dumps({s: {'multiwoz': [s]} for s in ('train', 'dev', 'test')}), encoding='utf-8')

    def write_rows(self, path, rows):
        path.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')

    def test_policy_and_provenance(self):
        for split, expected in [('train', 'train'), ('dev', 'val'), ('validation', 'val'),
                                ('val', 'val'), ('test', 'test'), ('excluded', 'excluded'),
                                (None, None), ('unknown', 'unknown')]:
            self.assertEqual(normalize_split(split), expected)
        row = record('dev', 'dev')
        before = copy.deepcopy(row)
        normalized = normalize_record_split(row)
        self.assertEqual(row, before)
        self.assertEqual(normalized['metadata']['original_split'], 'dev')
        self.assertEqual(normalized['metadata']['emotion_label'], 0)
        self.assertEqual(normalize_record_split(normalized), normalized)
        row['metadata']['original_split'] = 'test'
        with self.assertRaises(ValueError):
            normalize_record_split(row)

    def test_migration_membership_and_byte_preservation(self):
        rows = [record(s, s) for s in ('train', 'dev', 'test')]
        rows += [record('val', 'old-val', 'esconv'), record('excluded', 'excluded', 'esconv')]
        self.write_rows(self.source, rows)
        original_bytes = self.source.read_bytes()
        report = normalize_dataset(self.source, self.output, self.mapping)
        self.assertEqual(self.source.read_bytes(), original_bytes)
        self.assertEqual(report['changed_records'], 1)
        self.assertEqual(report['split_membership']['val']['after'], 2)
        self.assertEqual(report['split_membership']['dev']['after'], 0)
        before_lines = original_bytes.splitlines()
        after_lines = self.output.read_bytes().splitlines()
        for index in (0, 2, 3, 4):
            self.assertEqual(before_lines[index], after_lines[index])
        with self.assertRaises(FileExistsError):
            normalize_dataset(self.source, self.output)
        with self.assertRaises(ValueError):
            normalize_dataset(self.source, self.source)

    def test_verifier_rejects_payload_and_key_changes(self):
        original = record('dev', 'dev')
        self.write_rows(self.source, [original])
        for field, value in [('current_user', 'changed'), ('turn_id', '9'),
                             ('targets', [{'name': 'engagement', 'value': 2, 'mask': True}])]:
            normalized = normalize_record_split(original)
            normalized[field] = value
            self.write_rows(self.output, [normalized])
            with self.assertRaises(ValueError):
                verify_normalized_dataset(self.source, self.output)

    def test_verifier_rejects_overlap_and_wrong_official_split(self):
        rows = [record('train', 'same'), record('dev', 'same')]
        rows[1]['turn_id'] = '4'
        self.write_rows(self.source, rows)
        self.write_rows(self.output, [normalize_record_split(r) for r in rows])
        with self.assertRaisesRegex(ValueError, 'Conversation split overlap'):
            verify_normalized_dataset(self.source, self.output)
        self.write_rows(self.source, [record('dev', 'train')])
        self.write_rows(self.output, [normalize_record_split(record('dev', 'train'))])
        with self.assertRaisesRegex(ValueError, 'source split mismatch'):
            verify_normalized_dataset(self.source, self.output, self.mapping)


if __name__ == '__main__':
    unittest.main()
