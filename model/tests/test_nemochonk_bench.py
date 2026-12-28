from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import nemochonk_bench as bench


class BenchTests(unittest.TestCase):
    def test_model_is_the_served_name_of_the_pinned_checkpoint(self):
        self.assertEqual(bench.MODEL, 'NemoChonk-Nano-95B-A7B-Heretic')

    def test_single_step_zero_predicted_ms_timings_are_accepted(self):
        reply = {
            'timings': {
                'cache_n': 1024,
                'prompt_n': 12,
                'prompt_ms': 18.5,
                'predicted_n': 3,
                'predicted_ms': 0.0,
                'predicted_per_second': 0.0,
                'draft_n': 3,
                'draft_n_accepted': 2,
            },
            'usage': {
                'prompt_tokens': 1036,
                'completion_tokens': 3,
                'prompt_tokens_details': {'cached_tokens': 1024},
                'completion_tokens_details': {'reasoning_tokens': 0},
            },
        }
        parsed = bench.metrics(reply)
        self.assertEqual(parsed['prompt_tokens'], 1036)
        self.assertNotIn('decode_tps', parsed)
        self.assertEqual(parsed['reasoning_tokens'], 0)


if __name__ == '__main__':
    unittest.main()
