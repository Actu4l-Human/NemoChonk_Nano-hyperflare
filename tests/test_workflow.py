import contextlib
import errno
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from export import verify
from launch import core_path


class Workflow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = self.root / 'private state'

    def cli(self, *args, **env):
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=10,
                              env=dict(PATH=os.environ['PATH'], HOME=str(self.root),
                                       STATE_DIR=str(self.state), **env))

    def test_preview_never_creates_state_and_rejects_oversubscribed_slots(self):
        result = self.cli('./start.sh', '--dry-run', '--profile', 'native', PARALLEL='2')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--mtp-draft-tokens 0', result.stdout.splitlines()[-1])
        self.assertIn('--host 127.0.0.1', result.stdout)
        self.assertNotEqual(self.cli('./start.sh', '--dry-run', PARALLEL='5').returncode, 0)
        self.assertFalse(self.state.exists())

    def test_start_reuses_time_wait_port_but_rejects_live_listener(self):
        with socket.create_server(('127.0.0.1', 0)) as listener:
            address = listener.getsockname()
            env = dict(PORT=str(address[1]), HF_HUB_OFFLINE='1')
            busy = self.cli('./start.sh', **env)
            self.assertNotEqual(busy.returncode, 0)
            self.assertIn(os.strerror(errno.EADDRINUSE), busy.stderr)

            # Close the server side first so its port enters TIME_WAIT.
            with socket.create_connection(address, timeout=2) as client:
                listener.accept()[0].close()
                self.assertEqual(client.recv(1), b'')

        restart = self.cli('./start.sh', **env)
        self.assertNotIn(os.strerror(errno.EADDRINUSE), restart.stderr)
        self.assertTrue((self.state / 'config.toml').is_file(), restart.stderr)
    def test_missing_offline_core_and_insecure_state_fail_before_setup(self):
        result = self.cli('./start.sh', PREPARE='0', HF_HUB_OFFLINE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('matching prepared core', result.stderr)
        self.assertFalse(self.state.exists())
        self.state.mkdir()
        self.state.chmod(0o755)
        result = self.cli('./start.sh', '--dry-run')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('private directory', result.stderr)

    def test_existing_user_configuration_is_not_our_state(self):
        self.state.mkdir(mode=0o700)
        path = self.state / 'config.toml'
        path.write_text('user = "original"')
        result = self.cli('./scripts/prepare.sh', '--plan', HF_HUB_OFFLINE='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(path.read_text(), 'user = "original"')

    def test_wrong_checkpoint_digest_even_with_the_right_size(self):
        path = self.root / 'weight'
        path.write_bytes(b'1234')
        manifest = {'weight': (4, hashlib.sha256(b'1234').hexdigest())}
        verify(self.root, manifest)
        path.write_bytes(b'1235')
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            verify(self.root, manifest)

    def test_core_must_not_escape_cache(self):
        entry = self.state / 'cores' / 'entry'
        entry.mkdir(parents=True)
        outside = self.root / 'other'
        outside.write_bytes(b'data')
        (entry / 'model.safetensors').symlink_to(outside)
        with self.assertRaises(ValueError):
            core_path(self.state, str(entry))

    def test_stop_rejects_unrelated_process(self):
        self.state.mkdir(mode=0o700)
        with subprocess.Popen(['sleep', '10']) as child:
            try:
                (self.state / 'running.json').write_text(json.dumps({
                    'pid': child.pid, 'binary': '/unrelated/flare', 'lock': 3}))
                result = self.cli('./stop.sh')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('refusing to signal', result.stderr)
                self.assertIsNone(child.poll())
            finally:
                child.terminate()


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


class Bench(unittest.TestCase):
    def run_client(self, replies, *options):
        with endpoint(replies) as (port, requests):
            result = subprocess.run([sys.executable, '-B', 'tools/bench.py', '--port', port, '--case', 'json',
                                     '--warmup', '1', '--runs', '1', *options], cwd=ROOT,
                                    text=True, capture_output=True, timeout=5)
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
