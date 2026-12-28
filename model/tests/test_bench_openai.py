import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import bench_openai as bo


def sse(at, **chunk):
    return at, 'data: ' + json.dumps(chunk)


def delta(at, finish=None, **fields):
    return sse(at, choices=[{'delta': fields, 'finish_reason': finish}])


USAGE = {'prompt_tokens': 40, 'completion_tokens': 11,
         'prompt_tokens_details': {'cached_tokens': 0}, 'completion_tokens_details': {'reasoning_tokens': 6}}


class StreamScoring(unittest.TestCase):
    def events(self, finish='stop', usage=USAGE):
        return [delta(1.0, reasoning_content='think'), delta(1.5, reasoning='more'), (1.6, ''),
                delta(2.0, content='["Kai", '), delta(3.0, content='"Mira", "Zoe"]', finish=finish),
                sse(3.1, choices=[], usage=usage), (3.2, 'data: [DONE]'), delta(9.0, content='ignored')]

    def test_answer_excludes_reasoning_and_rate_spans_first_to_last_event(self):
        row = bo.score(bo.parse_stream(self.events()), ['Kai', 'Mira', 'Zoe'], 0.5)
        self.assertEqual(row['errors'], [])
        self.assertEqual((row['prompt_tokens'], row['predicted_n'], row['reasoning_tokens']), (40, 11, 6))
        self.assertAlmostEqual(row['ttft_ms'], 500.0)
        self.assertAlmostEqual(row['decode_tps'], 10 / 2.0)

    def test_length_finish_and_wrong_answer_are_reported(self):
        row = bo.score(bo.parse_stream(self.events(finish='length')), ['Zoe'], 0.5)
        self.assertEqual(row['errors'], ['truncated', 'wrong_answer'])

    def test_cached_tokens_are_kept_so_the_level_is_invalid(self):
        usage = dict(USAGE, prompt_tokens_details={'cached_tokens': 32})
        self.assertEqual(bo.score(bo.parse_stream(self.events(usage=usage)), ['Kai', 'Mira', 'Zoe'], 0)['cache_n'], 32)

    def test_missing_usage_is_invalid(self):
        events = [e for e in self.events() if 'usage' not in e[1]]
        self.assertIn('invalid_usage', bo.score(bo.parse_stream(events), ['Kai', 'Mira', 'Zoe'], 0)['errors'])
