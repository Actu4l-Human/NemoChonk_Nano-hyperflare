"""Qualification and benchmark clients against a fake OpenAI-compatible endpoint."""
import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / 'model/tools'
sys.path.insert(0, str(TOOLS))
from bench_load import measure  # noqa: E402
from qualify import ask, sampling  # noqa: E402
from workloads import Case  # noqa: E402


def tool_env():
    return {'PATH': os.environ['PATH'], 'PYTHONPATH': os.pathsep.join((str(ROOT / 'tools'), str(TOOLS)))}


@contextlib.contextmanager
def endpoint(replies):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(replies[len(requests) - 1]).encode())

        def log_message(self, *args):
            pass

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        try:
            yield str(server.server_port), requests
        finally:
            server.shutdown()
            thread.join()


def response(cached=0):
    return dict(model='NemoChonk-Nano-95B-A7B-Heretic',
                choices=[dict(finish_reason='stop', message=dict(content='["Kai", "Mira", "Zoe"]'))],
                usage=dict(prompt_tokens=80, completion_tokens=11, completion_tokens_details=dict(reasoning_tokens=3)),
                timings=dict(prompt_n=80-cached, cache_n=cached, prompt_ms=20, predicted_n=11,
                             predicted_ms=250, draft_n=8, draft_n_accepted=4))


class Qualification(unittest.TestCase):
    def test_truncation_does_not_score_and_seed_respects_core(self):
        reply = response()
        reply['choices'][0].update(finish_reason='length', message=dict(content='48'))
        card = dict(id=reply['model'], flare=dict(sampling_defaults=dict(top_k=1, temperature=1, seed=0)))
        case = Case('math', 'speed', 'What is 6 times 8?', lambda text: text == '48')
        with endpoint([reply]) as (port, requests):
            row = ask(SimpleNamespace(port=int(port), label='local', params=sampling(card, 123),
                                      suite='text', workers=1, save_answers=False), case)
        self.assertFalse(row['correct'])
        self.assertNotIn('answer', row)
        self.assertEqual((requests[0]['top_k'], requests[0]['temperature'], requests[0]['seed']), (1, 1, 123))

    def test_server_thinking_budget_must_be_declared_to_the_client(self):
        card = {'id': 'NemoChonk-Nano-95B-A7B-Heretic',
                'flare': {'sampling_defaults': {'top_k': -1}, 'thinking_token_budget': 3584}}
        with self.assertRaises(ValueError):
            sampling(card, 42)
        self.assertEqual(sampling(card, 42, 3584)['thinking_token_budget'], 3584)

    def test_image_answer_without_image_tokens_is_not_a_vision_result(self):
        reply = response()
        reply['usage']['prompt_tokens_details'] = {'multimodal_tokens': {'image': 0}}
        with endpoint([reply]) as (port, _):
            with self.assertRaisesRegex(ValueError, 'image token'):
                ask(SimpleNamespace(port=int(port), label='local', params={}, suite='vision', save_answers=False),
                    Case('colors', 'color', 'Read the color.', bool, b'pixels'))

    def test_load_retains_misses_but_rejects_cached_work(self):
        with endpoint([response() for _ in range(4)]) as (port, _):
            mixed = measure(int(port), 1, 0)
        self.assertEqual(mixed['correct'], 1)
        self.assertEqual(mixed['generated'], 44)
        with endpoint([response(64), response(), response(), response()]) as (port, _):
            cached = measure(int(port), 1, 0)
        self.assertFalse(cached['valid'])
        self.assertNotIn('aggregate_tps', cached)

    def test_budget_and_retrieval_controls_require_their_own_suites(self):
        for options in [('text', '--holdout'), ('vision', '--max-tokens', '8192'), ('mmlu', '--retrieve'),
                        ('mmlu', '--retry-capped', 'old', '--label', 'draft'),
                        ('mmlu', '--holdout', '--retry-capped', 'old', '--max-tokens', '16384'),
                        ('vision', '--thinking-budget', '1024'),
                        ('mmlu', '--thinking-budget', '0'),
                        ('mmlu', '--thinking-budget', '4096')]:
            with self.subTest(options=options):
                result = subprocess.run([sys.executable, '-EBs', str(TOOLS / 'qualify.py'), *options,
                                         '--receipt', 'new'], cwd=ROOT, env=tool_env(), capture_output=True,
                                        text=True, timeout=30)
                self.assertEqual(result.returncode, 2, result.stderr)


class Bench(unittest.TestCase):
    def run_client(self, replies, *options):
        with endpoint(replies) as (port, requests):
            result = subprocess.run([sys.executable, '-B', str(TOOLS / 'nemochonk_bench.py'), '--port', port,
                                     '--case', 'json', '--warmup', '1', '--runs', '1', *options], cwd=ROOT,
                                    env=tool_env(), text=True, capture_output=True, timeout=30)
            return result.returncode, json.loads(result.stdout), requests

    def test_cached_prompt_accounting_and_first_to_last_decode(self):
        status, result, requests = self.run_client([response(), response(64)], '--repeat-prefix')
        self.assertEqual(status, 0, result)
        self.assertEqual(requests[0]['cache_salt'], requests[1]['cache_salt'])
        self.assertEqual(result['summary']['prompt_n']['median'], 16)
        self.assertEqual(result['summary']['prompt_tokens']['median'], 80)
        self.assertEqual(result['summary']['decode_tps']['median'], 40)
        self.assertEqual(result['summary']['draft_acceptance'], 0.5)
        self.assertNotIn('Kai', json.dumps(result))

    def test_invalid_answers_and_measurements_never_count(self):
        bad = response()
        bad['choices'][0].update(finish_reason='length', message=dict(content='not the answer'))
        bad['timings']['draft_n_accepted'] = 9
        status, result, requests = self.run_client([response(), bad])
        self.assertNotEqual(requests[0]['cache_salt'], requests[1]['cache_salt'])
        self.assertEqual(status, 1)
        self.assertFalse(result['valid'])
        self.assertEqual(result['summary'], {})
        self.assertCountEqual(result['samples'][1]['errors'], ['wrong_answer', 'truncated', 'invalid_timings_or_usage'])

    def test_conflicting_cache_counters_invalidate_receipt(self):
        bad = response(64)
        bad['usage']['prompt_tokens_details'] = {'cached_tokens': 0}
        status, result, _ = self.run_client([response(), bad], '--repeat-prefix')
        self.assertEqual(status, 1)
        self.assertIn('invalid_timings_or_usage', result['samples'][1]['errors'])

    def test_cache_miss_is_not_a_warm_measurement(self):
        status, result, _ = self.run_client([response(), response()], '--repeat-prefix')
        self.assertEqual(status, 1)
        self.assertIn('cache_miss', result['samples'][1]['errors'])


if __name__ == '__main__':
    unittest.main()
