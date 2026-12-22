from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from retrieval import retrieve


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
