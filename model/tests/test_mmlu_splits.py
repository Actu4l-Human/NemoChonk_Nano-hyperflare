import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

try:
    import duckdb
except ImportError:  # model/requirements/eval.txt is installed by model/ci.sh, not by the offline core check
    raise unittest.SkipTest('duckdb is not installed (model/requirements/eval.txt)')

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import mmlu_cases as mmlu


class MmluSplits(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.receipt = self.root / 'quality.jsonl'
        self.addCleanup(setattr, mmlu, 'TEST_SHA256', mmlu.TEST_SHA256)

    def dataset(self, size=14 * 27, subjects=14):
        path = self.root / mmlu.TEST_FILE
        path.parent.mkdir(exist_ok=True)
        duckdb.sql("""
            SELECT i AS question_id, 'subject-' || (i % 14) AS category, 'Question ' || i AS question,
                   ['first', 'second'] AS options, 'B' AS answer, 1 AS answer_index
            FROM range(?) AS t(i) WHERE i % 14 < ?
        """, params=[size, subjects]).write_parquet(str(path))
        mmlu.TEST_SHA256 = hashlib.sha256(path.read_bytes()).hexdigest()

    def test_original_and_holdout_keep_salted_order_within_each_subject(self):
        self.dataset()
        original = list(mmlu.mmlu_cases(self.root))
        holdout = list(mmlu.mmlu_cases(self.root, holdout=True))
        ordered = sorted(range(14 * 27), key=lambda i: hashlib.sha256(f'gb10-v1:{i}'.encode()).digest())
        for cases, window in ((original, slice(12)), (holdout, slice(12, 26))):
            ids = [int(case.key.removeprefix('mmlu-')) for case in cases]
            selected = set(ids)
            self.assertEqual(ids, [i for i in ordered if i in selected])
            for subject in range(14):
                expected = [i for i in ordered if i % 14 == subject][window]
                self.assertEqual([i for i in ids if i % 14 == subject], expected)
        self.assertEqual(original[0].prompt, 'The following is a multiple choice question about subject-10.\n\n'
                         'Question 38\n\nA. first\nB. second\n\nThink it through, then finish with a final line '
                         'of the form "Answer: X" where X is the letter.')
        self.assertTrue(original[0].score('Answer: B'))
        self.assertFalse(original[0].score('Answer: A'))

    def test_rejects_incomplete_subjects_and_quotas(self):
        self.dataset(subjects=13)
        with self.assertRaises(ValueError):
            list(mmlu.mmlu_cases(self.root))
        self.dataset(size=14 * 26 - 1)
        self.assertEqual(len(list(mmlu.mmlu_cases(self.root, 25))), 14 * 25)
        with self.assertRaises(ValueError):
            list(mmlu.mmlu_cases(self.root, 26))
        with self.assertRaises(ValueError):
            list(mmlu.mmlu_cases(self.root, holdout=True))

    def baseline(self):
        self.dataset()
        rows = [dict(label='draft', group='mmlu', key=case.key, finish='stop', predicted_n=64, workers=4,
                     correct=False, params=dict(max_tokens=4096, seed=42)) for case in mmlu.mmlu_cases(self.root)]
        rows[0].update(finish='length', predicted_n=4096)
        return rows

    def retry(self, rows, label='draft'):
        self.receipt.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        cases = mmlu.capped_cases(self.root, self.receipt, label, params=dict(seed=42), workers=4)
        return [case.key for case in cases]

    def test_only_length_finishes_retry_in_original_order(self):
        rows = self.baseline()
        rows[-1].update(finish='length', predicted_n=4096, answer='Answer: B')
        rows[1].update(predicted_n=4096, answer='Answer: A')
        rows.append(dict(group='vision', label='other', finish='length', key='photo'))
        self.assertEqual(self.retry(reversed(rows)), ['mmlu-38', 'mmlu-44'])

    def test_rejects_partial_duplicate_foreign_or_uncapped_receipts(self):
        rows = self.baseline()
        for bad in (rows[:-1], rows + [rows[1]], rows[:-1] + [dict(rows[-1], key='mmlu-17')],
                    [dict(rows[0], finish='stop')] + rows[1:]):
            with self.assertRaises(ValueError):
                self.retry(bad)
        with self.assertRaises(ValueError):
            self.retry(rows, 'other')

    def test_rejects_unseeded_or_different_budget_runs_even_if_uniform(self):
        rows = self.baseline()
        for params in (dict(max_tokens=4096), dict(seed=True, max_tokens=4096), dict(seed=42, max_tokens=8192)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.retry(dict(row, params=params) for row in rows)

    def test_rejects_inconsistent_labels_parameters_and_finishes(self):
        rows = self.baseline()
        for changes in (dict(label='other'), dict(workers=1),
                        dict(params=dict(max_tokens=4096, seed=43)), dict(params=dict(max_tokens=8192, seed=42)),
                        dict(predicted_n=4095), dict(correct=True), dict(finish='error')):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.retry([dict(rows[0], **changes)] + rows[1:])
