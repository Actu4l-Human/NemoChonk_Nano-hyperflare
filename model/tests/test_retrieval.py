from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from retrieval import retrieve, retrieve_hybrid, stage_prefix


class Retrieval(unittest.TestCase):
    def test_partial_final_chunk_and_exact_numbers(self):
        text = '170\n117\n017\n-17\n17.2\nA17\n17B\nother\nBox [17]'
        self.assertEqual(retrieve(text, '17?', chunk_lines=2), 'Box [17]')
        self.assertEqual(retrieve(text, '17.2', chunk_lines=1), '17.2\n')

    def test_adjacent_matches_keep_whole_chunks_once(self):
        text = 'before\r\nBLUE\r\nblue green\r\nafter\r\nomit\r\nomit\r\n'
        self.assertEqual(retrieve(text, 'Blue green', chunk_lines=2),
                         'before\r\nBLUE\r\nblue green\r\nafter\r\n')

    def test_question_selects_disjoint_chunks(self):
        text = 'İstanbul forecast\nclouds\nwind\nsun\nİstanbul rainfall\n2 mm'
        self.assertEqual(retrieve(text, 'What was the rainfall in İSTANBUL?', chunk_lines=2),
                         'İstanbul forecast\nclouds\nİstanbul rainfall\n2 mm')

    def test_rank_by_rarity_but_return_in_source_order(self):
        text = 'oak west\n' * 5 + 'cedar\ncedar birch'
        self.assertEqual(retrieve(text, 'oak west cedar birch', chunk_lines=1, top_k=2),
                         'cedar\ncedar birch')

    def test_repetition_does_not_break_earliest_tie(self):
        text = 'München\nZürich Zürich Zürich\nMünchen\nZürich'
        self.assertEqual(retrieve(text, 'MÜNCHEN zürich zürich', chunk_lines=1, top_k=1), 'München\n')

    def test_duplicate_lines_and_blanks_count_toward_chunk_size(self):
        text = 'omit\n\nmatch\nmatch\n\nkeep\nmatch\n\n'
        self.assertEqual(retrieve(text, 'match', chunk_lines=2), 'match\nmatch\nmatch\n\n')

    def test_no_matches(self):
        for query in ('', '   ', '!?', 'rain', 'unrelated question'):
            with self.subTest(query=query):
                self.assertEqual(retrieve('rainfall\nsunshine', query), '')
        self.assertEqual(retrieve('', 'rain'), '')
        self.assertEqual(retrieve('rain', 'rain', top_k=0), '')

    def test_invalid_limits(self):
        with self.assertRaises(ValueError):
            retrieve('rain', 'rain', chunk_lines=0)
        with self.assertRaises(ValueError):
            retrieve('rain', 'rain', top_k=-1)

    def test_hybrid_recovers_64_line_boundary_split_without_duplicating_lines(self):
        lines = [f'filler line {idx:03d}\n' for idx in range(192)]
        lines[63] = 'VaultKeyAlpha: primary-handle\n'
        lines[64] = 'RotationEpoch7: 88412099\n'
        lines[150] = 'VaultKeyAlpha: stale-reference\n'
        document = ''.join(lines)

        fixed_top1 = retrieve(document, 'VaultKeyAlpha RotationEpoch7', chunk_lines=64, top_k=1)
        self.assertFalse('VaultKeyAlpha: primary-handle\n' in fixed_top1 and 'RotationEpoch7: 88412099\n' in fixed_top1)

        hybrid_top1 = retrieve_hybrid(document, 'VaultKeyAlpha RotationEpoch7', chunk_lines=64, top_k=1)
        self.assertIn('VaultKeyAlpha: primary-handle\nRotationEpoch7: 88412099\n', hybrid_top1)

        hybrid_multi = retrieve_hybrid(document, 'VaultKeyAlpha RotationEpoch7', chunk_lines=64, top_k=4)
        returned_lines = hybrid_multi.splitlines(keepends=True)
        self.assertEqual(len(returned_lines), len(set(returned_lines)))
        indices = [lines.index(line) for line in returned_lines]
        self.assertEqual(indices, sorted(indices))

        tail_doc = 'pad1\npad2\npad3\npad4\nneedle\n'
        self.assertEqual(
            retrieve(tail_doc, 'needle', chunk_lines=4, stride_lines=2, bm25=True, top_k=1),
            'pad3\npad4\nneedle\n',
        )

    def test_bm25_favors_concise_dense_chunk_over_diluted_chunk(self):
        diluted = 'quasar ' + ('filler ' * 45) + '\nextra padding words\n'
        concise = 'quasar quasar\nsignal peak\n'
        document = diluted + concise

        self.assertEqual(retrieve(document, 'quasar', chunk_lines=2, top_k=1, bm25=False), diluted)
        self.assertEqual(retrieve(document, 'quasar', chunk_lines=2, top_k=1, bm25=True), concise)

        tied = 'beacon alpha\nbeacon omega\n'
        self.assertEqual(retrieve(tied, 'beacon', chunk_lines=1, top_k=1, bm25=True), 'beacon alpha\n')

    def test_trigrams_recover_identifier_stems_and_reject_short_or_disjoint_queries(self):
        document = (
            'def load_config(path):\n    return path\n'
            'def auth_token_validation(header):\n    return True\n'
            'class PaymentLedgerSync:\n    pass\n'
        )
        self.assertEqual(retrieve(document, 'AuthTokenValidator', chunk_lines=2, trigrams=False), '')
        self.assertEqual(
            retrieve(document, 'AuthTokenValidator', chunk_lines=2, top_k=1, trigrams=True),
            'def auth_token_validation(header):\n    return True\n',
        )
        self.assertEqual(
            retrieve_hybrid(document, 'payment_ledger_synchronizer', chunk_lines=2, stride_lines=2, top_k=1),
            'class PaymentLedgerSync:\n    pass\n',
        )

        for query in ('', '   ', '!?', 'ab', 'a_b', '1.23', 'to be', 'zephyr quartz'):
            with self.subTest(query=query):
                self.assertEqual(retrieve(document, query, chunk_lines=2, trigrams=True), '')
                self.assertEqual(retrieve_hybrid(document, query, chunk_lines=2), '')

    def test_stage_prefix_preserves_order_endings_budget_and_non_duplication(self):
        rows = [f'Row {idx:04d}: steady telemetry payload segment\r\n' for idx in range(7200)]
        rows[1400] = 'Row 1400: def auth_token_validation(secret_handle)\r\n'
        rows[5100] = 'Row 5100: RotationEpoch7 = 99102477\r\n'
        rows[-1] = 'Row 7199: terminal archive footer'
        document = ''.join(rows)
        self.assertGreater(len(document), 256 * 1024)

        staged = stage_prefix(
            document,
            ('AuthTokenValidator', 'RotationEpoch7'),
            chunk_lines=64,
            stride_lines=32,
            max_chunks=12,
            per_query_k=2,
        )
        staged_lines = staged.splitlines(keepends=True)
        self.assertLessEqual(len(staged_lines), 12 * 64)
        self.assertEqual(len(staged_lines), len(set(staged_lines)))
        self.assertEqual(staged_lines[0], rows[0])
        self.assertEqual(staged_lines[-1], rows[-1])
        self.assertIn(rows[1400], staged_lines)
        self.assertIn(rows[5100], staged_lines)
        self.assertTrue(all(line.endswith('\r\n') for line in staged_lines[:-1]))
        self.assertFalse(staged_lines[-1].endswith('\r\n'))

        row_numbers = [int(line[4:8]) for line in staged_lines]
        self.assertEqual(row_numbers, sorted(row_numbers))
        mid_landmarks = [num for num in row_numbers if 2200 <= num <= 4400]
        self.assertTrue(mid_landmarks)

        short_doc = 'first\r\nsecond\r\nthird'
        self.assertEqual(stage_prefix(short_doc, max_chunks=8), short_doc)

    def test_extended_validation(self):
        for bad_stride in (0, -1, 5, True, 1.5):
            with self.subTest(stride_lines=bad_stride):
                with self.assertRaises(ValueError):
                    retrieve('a\nb\n', 'a', chunk_lines=4, stride_lines=bad_stride)
        with self.assertRaises(ValueError):
            retrieve('a\n', 'a', bm25=1)
        with self.assertRaises(ValueError):
            retrieve('a\n', 'a', trigrams='yes')
        with self.assertRaises(ValueError):
            retrieve_hybrid('a\n', 'a', chunk_lines=0)
        with self.assertRaises(ValueError):
            stage_prefix('a\n', max_chunks=0)
        with self.assertRaises(ValueError):
            stage_prefix('a\n', per_query_k=-1)
        with self.assertRaises(ValueError):
            stage_prefix('a\n', 'not-a-query-sequence')
        with self.assertRaises(ValueError):
            stage_prefix('a\n', chunk_lines=16, stride_lines=32)
