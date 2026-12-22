from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import bench_prefix as bp


class BenchPrefixTests(unittest.TestCase):
    def test_distinct_targets_exclude_cold_locker_zero_and_never_repeat(self):
        targets = bp.distinct_targets(1360, 16)
        self.assertEqual(len(targets), 16)
        self.assertEqual(len(set(targets)), 16)
        self.assertNotIn(0, targets)
        self.assertTrue(all(1 <= idx < 1360 for idx in targets))
        with self.assertRaises(ValueError):
            bp.measure_prefix(8888, warm_queries=2, concurrency=4)
        with self.assertRaises(ValueError):
            bp.measure_prefix(8888, effort='medium')

    def test_serial_concurrent_miss_error_and_cli_exclusive_receipt(self):
        seen_salts: list[str] = []
        seen_lockers: list[int] = []
        barrier = threading.Barrier(2, timeout=5)
        lock = threading.Lock()
        state = {
            'calls': 0,
            'wrong_warm': False,
            'concurrent': False,
            'warm_hits': True,
            'partial_warm_tokens': 0,
            'cold_contaminated': False,
            'http_error': False,
        }

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                if self.path == '/v1/models':
                    raw = json.dumps({'data': [{'id': bp.bench.MODEL, 'flare': {'max_concurrency': 4}}]}).encode()
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                if state['http_error']:
                    self.send_response(503)
                    self.end_headers()
                    return
                length = int(self.headers['Content-Length'])
                body = json.loads(self.rfile.read(length))
                sys_msg = body['messages'][0]['content']
                user_msg = body['messages'][1]['content']
                m_q = re.search(r'locker (\d{6})', user_msg)
                assert m_q is not None
                locker = int(m_q.group(1))
                m_ans = re.search(rf'Locker {locker:06d}: (\d{{8}})', sys_msg)
                assert m_ans is not None
                answer = m_ans.group(1)
                with lock:
                    turn_no = state['calls']
                    state['calls'] += 1
                    seen_salts.append(body['cache_salt'])
                    seen_lockers.append(locker)
                if state['concurrent'] and turn_no in (1, 2):
                    barrier.wait()
                is_warm = turn_no > 0
                if is_warm and state['wrong_warm']:
                    answer = '00000000'
                if is_warm:
                    cache_n = state['partial_warm_tokens'] or (14990 if state['warm_hits'] else 0)
                else:
                    cache_n = 14990 if state['cold_contaminated'] else 0
                prompt_n = 15006 - cache_n
                reply = {
                    'model': bp.bench.MODEL,
                    'choices': [{'finish_reason': 'stop', 'message': {'content': answer}}],
                    'timings': {
                        'cache_n': cache_n,
                        'prompt_n': prompt_n,
                        'prompt_ms': 72.5 if cache_n else 3000.0,
                        'predicted_n': 6,
                        'predicted_ms': 100.0,
                        'predicted_per_second': 50.0,
                        'draft_n': 6,
                        'draft_n_accepted': 3,
                    },
                    'usage': {
                        'prompt_tokens': 15006,
                        'completion_tokens': 6,
                        'prompt_tokens_details': {'cached_tokens': cache_n},
                        'completion_tokens_details': {'reasoning_tokens': 3},
                    },
                }
                raw = json.dumps(reply).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            port = server.server_address[1]

            # Default random salts differ across runs
            r1 = bp.measure_prefix(port, records=64, warm_queries=2, concurrency=1)
            s_first = seen_salts[0]
            seen_salts.clear()
            state['calls'] = 0
            r2 = bp.measure_prefix(port, records=64, warm_queries=2, concurrency=1)
            self.assertTrue(r1['valid'] and r2['valid'])
            self.assertNotEqual(s_first, seen_salts[0])

            # Concurrent overlap
            seen_lockers.clear()
            state.update(calls=0, concurrent=True)
            conc = bp.measure_prefix(port, records=64, warm_queries=4, concurrency=2, salt='s2')
            self.assertTrue(conc['valid'] and conc['overlap'])
            self.assertEqual(len(set(seen_lockers)), 5)

            # Warm miss fails closed by default, allowed when require_warm_hits=False
            state.update(calls=0, concurrent=False, warm_hits=False)
            miss_strict = bp.measure_prefix(port, records=64, warm_queries=2, concurrency=1)
            self.assertFalse(miss_strict['valid'])
            state['calls'] = 0
            miss_baseline = bp.measure_prefix(port, records=64, warm_queries=2, concurrency=1, require_warm_hits=False)
            self.assertTrue(miss_baseline['valid'])
            self.assertEqual(miss_baseline['warm_hits'], 0)

            # Trivial partial cache hit (e.g. 8 BOS tokens out of 15,006) does not count as a warm system-prefix hit
            state.update(calls=0, warm_hits=True, partial_warm_tokens=8)
            partial = bp.measure_prefix(port, records=64, warm_queries=2, concurrency=1)
            self.assertFalse(partial['valid'])
            self.assertEqual(partial['warm_hits'], 0)
            state['partial_warm_tokens'] = 0

            # Contaminated cold turn 0 always invalid
            state.update(calls=0, warm_hits=True, cold_contaminated=True)
            contam = bp.measure_prefix(port, records=64, warm_queries=2, concurrency=1)
            self.assertFalse(contam['valid'])

            # HTTP 503 produces valid=False without KeyError
            state.update(calls=0, cold_contaminated=False, http_error=True)
            err = bp.measure_prefix(port, records=64, warm_queries=2, concurrency=1)
            self.assertFalse(err['valid'])
            self.assertIsNone(err['cold_prompt_ms'])

            # CLI end-to-end check, bad-arg non-creation, and exclusive receipt protection
            state.update(calls=0, http_error=False)
            with tempfile.TemporaryDirectory() as temp:
                bad_rec = Path(temp) / 'bad.json'
                bad_cli = subprocess.run(
                    [sys.executable, '-EBs', 'tools/bench_prefix.py', '--port', str(port),
                     '--concurrency', '4', '--warm-queries', '2', '--receipt', str(bad_rec)],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(bad_cli.returncode, 0)
                self.assertFalse(bad_rec.exists())

                rec = Path(temp) / 'prefix.json'
                cmd = [sys.executable, '-EBs', 'tools/bench_prefix.py', '--port', str(port),
                       '--records', '64', '--warm-queries', '2', '--receipt', str(rec)]
                ok = subprocess.run(cmd, capture_output=True, text=True)
                self.assertEqual(ok.returncode, 0, ok.stderr)
                self.assertTrue(rec.is_file())
                dup = subprocess.run(cmd, capture_output=True, text=True)
                self.assertNotEqual(dup.returncode, 0)
            server.shutdown()
