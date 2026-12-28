from __future__ import annotations

from contextlib import closing
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import MappingProxyType
from typing import Any
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import reasoning_policy as rp


def _make_reply(
    finish: str,
    *,
    content: str = '42',
    prompt_tokens: int = 40,
    completion_tokens: int = 100,
    reasoning_tokens: int | None = 80,
) -> dict[str, Any]:
    usage: dict[str, Any] = {
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
    }
    if reasoning_tokens is not None:
        usage['completion_tokens_details'] = {'reasoning_tokens': reasoning_tokens}
    return {
        'id': 'chatcmpl-test',
        'model': 'nemochonk-nano-hyperflare',
        'choices': [{'index': 0, 'finish_reason': finish, 'message': {'role': 'assistant', 'content': content}}],
        'usage': usage,
    }


class ReasoningPolicyTests(unittest.TestCase):
    def test_proportional_budget_scaling_caps_and_validation(self) -> None:
        self.assertEqual(rp.proportional_budget(4096), 3584)
        self.assertEqual(rp.proportional_budget(8192), 7168)
        self.assertEqual(rp.proportional_budget(16384), 14336)
        self.assertEqual(rp.proportional_budget(1024, ratio=0.875, min_answer_tokens=256), 768)
        self.assertEqual(rp.proportional_budget(257, ratio=0.875, min_answer_tokens=256), 1)
        self.assertIsNone(rp.proportional_budget(256))
        self.assertIsNone(rp.proportional_budget(128))
        self.assertIsNone(rp.proportional_budget(300, ratio=0.001, min_answer_tokens=256))

        bad_max_values: tuple[Any, ...] = (0, -5, True, False, 4096.0, '4096', None)
        for bad_max in bad_max_values:
            with self.subTest(bad_max=bad_max), self.assertRaises(ValueError):
                rp.proportional_budget(bad_max)

        bad_ratios: tuple[Any, ...] = (0.0, 1.0, -0.1, 1.5, float('nan'), float('inf'), True, False, '0.875')
        for bad_ratio in bad_ratios:
            with self.subTest(bad_ratio=bad_ratio), self.assertRaises(ValueError):
                rp.proportional_budget(4096, ratio=bad_ratio)

        bad_mins: tuple[Any, ...] = (0, -1, True, False, 256.0, '256')
        for bad_min in bad_mins:
            with self.subTest(bad_min=bad_min), self.assertRaises(ValueError):
                rp.proportional_budget(4096, min_answer_tokens=bad_min)

    def test_apply_policy_immutability_and_overrides(self) -> None:
        orig = {'model': 'flare', 'max_tokens': 4096, 'reasoning_effort': 'low'}
        frozen = MappingProxyType(dict(orig))
        shaped = rp.apply_policy(frozen)
        self.assertEqual(orig, {'model': 'flare', 'max_tokens': 4096, 'reasoning_effort': 'low'})
        self.assertEqual(shaped['thinking_token_budget'], 3584)

        comp = rp.apply_policy({'max_completion_tokens': 8192})
        self.assertEqual(comp['thinking_token_budget'], 7168)

        comp_with_none = rp.apply_policy({'max_tokens': None, 'max_completion_tokens': 16384})
        self.assertEqual(comp_with_none['thinking_token_budget'], 14336)

        both = rp.apply_policy({'max_tokens': 4096, 'max_completion_tokens': 8192})
        self.assertEqual(both['thinking_token_budget'], 3584)

        explicit = rp.apply_policy({'max_tokens': 8192, 'thinking_token_budget': 1024})
        self.assertEqual(explicit['thinking_token_budget'], 1024)

        explicit_zero = rp.apply_policy({'max_tokens': 8192, 'thinking_token_budget': 0})
        self.assertEqual(explicit_zero['thinking_token_budget'], 0)

        effort_none = rp.apply_policy({'max_tokens': 8192, 'reasoning_effort': 'none'})
        self.assertNotIn('thinking_token_budget', effort_none)

        small = rp.apply_policy({'max_tokens': 256})
        self.assertNotIn('thinking_token_budget', small)

        no_limit = rp.apply_policy({'messages': []})
        self.assertNotIn('thinking_token_budget', no_limit)

        invalid_limit = rp.apply_policy({'max_tokens': True, 'max_completion_tokens': 4096})
        self.assertNotIn('thinking_token_budget', invalid_limit)

    def test_complete_with_policy_single_and_retry_rescue(self) -> None:
        seen: list[dict[str, Any]] = []

        def ok_sender(req: dict[str, Any]) -> dict[str, Any]:
            seen.append(dict(req))
            return _make_reply('stop', prompt_tokens=30, completion_tokens=120, reasoning_tokens=None)

        payload = MappingProxyType({'model': 'flare', 'max_tokens': 4096})
        reply, meta = rp.complete_with_policy(ok_sender, payload, retry_max_tokens=16384)
        self.assertEqual(reply['choices'][0]['finish_reason'], 'stop')
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0]['thinking_token_budget'], 3584)
        self.assertEqual(
            meta,
            {
                'attempts': 1,
                'retried': False,
                'initial_finish': 'stop',
                'final_finish': 'stop',
                'injected_budgets': [3584],
                'total_prompt_tokens': 30,
                'total_completion_tokens': 120,
                'total_reasoning_tokens': 0,
            },
        )

        _, empty_meta = rp.complete_with_policy(
            lambda _: {'choices': [], 'usage': {'prompt_tokens': 12, 'completion_tokens': 0}},
            {'max_tokens': 4096},
            retry_max_tokens=16384,
        )
        self.assertIsNone(empty_meta['initial_finish'])
        self.assertEqual(empty_meta['attempts'], 1)

        seen.clear()

        def rescue_sender(req: dict[str, Any]) -> dict[str, Any]:
            seen.append(dict(req))
            if len(seen) == 1:
                return _make_reply('length', content='', prompt_tokens=50, completion_tokens=4096, reasoning_tokens=3584)
            return _make_reply('stop', content='final answer', prompt_tokens=50, completion_tokens=4800, reasoning_tokens=4100)

        reply2, meta2 = rp.complete_with_policy(
            rescue_sender,
            MappingProxyType({'model': 'flare', 'max_tokens': 4096, 'cache_salt': 'abc'}),
            retry_max_tokens=16384,
        )
        self.assertEqual([r['cache_salt'] for r in seen], ['abc', 'abc-retry'])
        self.assertEqual(reply2['choices'][0]['message']['content'], 'final answer')
        self.assertEqual([r['max_tokens'] for r in seen], [4096, 16384])
        self.assertEqual([r['thinking_token_budget'] for r in seen], [3584, 14336])
        self.assertEqual(
            meta2,
            {
                'attempts': 2,
                'retried': True,
                'initial_finish': 'length',
                'final_finish': 'stop',
                'injected_budgets': [3584, 14336],
                'total_prompt_tokens': 100,
                'total_completion_tokens': 8896,
                'total_reasoning_tokens': 7684,
            },
        )

        seen.clear()
        rp.complete_with_policy(
            rescue_sender,
            {'model': 'flare', 'max_completion_tokens': 8192},
            retry_max_tokens=16384,
        )
        self.assertEqual([r['max_completion_tokens'] for r in seen], [8192, 16384])
        self.assertTrue(all('max_tokens' not in r for r in seen))
        self.assertEqual([r['thinking_token_budget'] for r in seen], [7168, 14336])

        seen.clear()
        _, meta_keep_explicit = rp.complete_with_policy(
            rescue_sender,
            {'model': 'flare', 'max_tokens': 4096, 'thinking_token_budget': 2000},
            retry_max_tokens=16384,
        )
        self.assertEqual(meta_keep_explicit['injected_budgets'], [2000, 2000])

        seen.clear()
        _, meta_drop_oversized_explicit = rp.complete_with_policy(
            rescue_sender,
            {'model': 'flare', 'max_tokens': 4096, 'thinking_token_budget': 16384},
            retry_max_tokens=16384,
        )
        self.assertEqual(meta_drop_oversized_explicit['injected_budgets'], [16384, 14336])

        seen.clear()
        _, meta_no_retry_cap = rp.complete_with_policy(
            rescue_sender,
            {'model': 'flare', 'max_tokens': 16384},
            retry_max_tokens=16384,
        )
        self.assertEqual(meta_no_retry_cap['attempts'], 1)
        self.assertFalse(meta_no_retry_cap['retried'])

        seen.clear()
        _, meta_stream = rp.complete_with_policy(
            rescue_sender,
            {'model': 'flare', 'max_tokens': 4096, 'stream': True},
            retry_max_tokens=16384,
        )
        self.assertEqual(meta_stream['attempts'], 1)
        self.assertFalse(meta_stream['retried'])

        seen.clear()
        _, meta_no_auto = rp.complete_with_policy(
            rescue_sender,
            {'model': 'flare', 'max_tokens': 4096},
            auto_budget=False,
            retry_max_tokens=16384,
        )
        self.assertEqual(meta_no_auto['attempts'], 2)
        self.assertEqual(meta_no_auto['injected_budgets'], [None, None])

        bad_retries: tuple[Any, ...] = (-1, True, 16384.0, '16384')
        for bad_retry in bad_retries:
            with self.subTest(bad_retry=bad_retry), self.assertRaises(ValueError):
                rp.complete_with_policy(ok_sender, {'max_tokens': 4096}, retry_max_tokens=bad_retry)

    def test_http_proxy_roundtrips_streaming_and_passthrough(self) -> None:
        recorded_chat: list[dict[str, Any]] = []
        lock = threading.Lock()
        first_chunk_seen = threading.Event()
        mode = {'truncate_below': 0, 'chunked_sse': False}

        class UpstreamHandler(BaseHTTPRequestHandler):
            protocol_version = 'HTTP/1.1'

            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                if self.path == '/v1/models':
                    raw = json.dumps({'object': 'list', 'data': [{'id': 'nemochonk-nano-hyperflare'}]}).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if self.path == '/health':
                    raw = b'{"status":"ok"}'
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if self.path == '/metrics':
                    raw = b'flare_requests_total 7\n'
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/plain; version=0.0.4')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                raw = b'not found'
                self.send_response(404)
                self.send_header('Content-Type', 'text/plain')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                length = int(self.headers.get('Content-Length', '0'))
                raw_req = self.rfile.read(length)
                if self.path == '/tokenize':
                    payload = json.loads(raw_req.decode('utf-8'))
                    raw = json.dumps({'count': len(payload.get('content', '').split()), 'ct': self.headers.get('Content-Type')}).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Cache-Control', self.headers.get('Cache-Control', 'none'))
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                if self.path == '/v1/chat/completions':
                    body = json.loads(raw_req.decode('utf-8'))
                    with lock:
                        recorded_chat.append(body)
                    if body.get('stream'):
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream')
                        self.send_header('Cache-Control', 'no-cache')
                        if mode['chunked_sse']:
                            self.send_header('Transfer-Encoding', 'chunked')
                            self.end_headers()
                            c1 = b'data: {"delta":"chunk-1"}\n\n'
                            c2 = b'data: {"delta":"chunk-2"}\n\ndata: [DONE]\n\n'
                            self.wfile.write(f'{len(c1):x}\r\n'.encode('ascii') + c1 + b'\r\n')
                            self.wfile.flush()
                            if first_chunk_seen.wait(timeout=5.0):
                                self.wfile.write(f'{len(c2):x}\r\n'.encode('ascii') + c2 + b'\r\n0\r\n\r\n')
                                self.wfile.flush()
                            return
                        self.close_connection = True
                        self.end_headers()
                        self.wfile.write(b'data: {"delta":"chunk-1"}\n\n')
                        self.wfile.flush()
                        if not first_chunk_seen.wait(timeout=5.0):
                            return
                        self.wfile.write(b'data: {"delta":"chunk-2"}\n\ndata: [DONE]\n\n')
                        self.wfile.flush()
                        return

                    limit = body.get('max_tokens', 0)
                    if mode['truncate_below'] and limit < mode['truncate_below']:
                        reply = _make_reply('length', content='', prompt_tokens=64, completion_tokens=limit, reasoning_tokens=body.get('thinking_token_budget', 0))
                    else:
                        reply = _make_reply('stop', content='rescued-ok', prompt_tokens=64, completion_tokens=512, reasoning_tokens=300)
                    raw = json.dumps(reply).encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'application/json')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                self.send_response(404)
                self.send_header('Content-Length', '0')
                self.end_headers()

        with self.assertRaises(ValueError):
            rp.PolicyProxyServer(('0.0.0.0', 0), upstream_port=8888)

        with ThreadingHTTPServer(('127.0.0.1', 0), UpstreamHandler) as upstream:
            up_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
            up_thread.start()
            up_port = upstream.server_address[1]

            with self.assertRaises(ValueError):
                rp.PolicyProxyServer(port=up_port, upstream_port=up_port)

            with rp.start_proxy(port=0, upstream_port=up_port, auto_budget=True, retry_max_tokens=16384) as proxy:
                self.assertEqual(proxy.server_address[0], '127.0.0.1')
                proxy_port = proxy.port

                with closing(HTTPConnection('127.0.0.1', proxy_port, timeout=10)) as conn:
                    conn.request('GET', '/v1/models')
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.getheader('Cache-Control'), 'no-store')
                        models = json.loads(resp.read())
                        self.assertEqual(models['data'][0]['id'], 'nemochonk-nano-hyperflare')

                with closing(HTTPConnection('127.0.0.1', proxy_port, timeout=10)) as conn:
                    conn.request('GET', '/health')
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(json.loads(resp.read()), {'status': 'ok'})

                with closing(HTTPConnection('127.0.0.1', proxy_port, timeout=10)) as conn:
                    conn.request('GET', '/metrics')
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.getheader('Content-Type'), 'text/plain; version=0.0.4')
                        self.assertEqual(resp.read(), b'flare_requests_total 7\n')

                with closing(HTTPConnection('127.0.0.1', proxy_port, timeout=10)) as conn:
                    tok_req = json.dumps({'content': 'one two three'}).encode('utf-8')
                    conn.request('POST', '/tokenize', body=tok_req, headers={'Content-Type': 'application/json', 'Cache-Control': 'max-age=0'})
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.getheader('Cache-Control'), 'max-age=0')
                        self.assertEqual(json.loads(resp.read()), {'count': 3, 'ct': 'application/json'})

                with closing(HTTPConnection('127.0.0.1', proxy_port, timeout=10)) as conn:
                    conn.request('GET', '/missing')
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 404)
                        self.assertEqual(resp.read(), b'not found')

                import socket as _sock
                for bad_line in (b'POST //v1/chat/completions HTTP/1.1\r\n',
                                 b'GET http://example.com/v1/models HTTP/1.1\r\n',
                                 b'POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n-1\r\n\r\n'):
                    with _sock.create_connection(('127.0.0.1', proxy_port), timeout=5) as raw_s:
                        if b'Transfer-Encoding' in bad_line:
                            raw_s.sendall(bad_line.replace(b'\r\n\r\n', b'\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n', 1))
                        else:
                            raw_s.sendall(bad_line + b'Host: 127.0.0.1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n')
                        status_line = raw_s.recv(4096).splitlines()[0]
                        self.assertIn(b' 400 ', status_line)

                recorded_chat.clear()
                with closing(HTTPConnection('127.0.0.1', proxy_port, timeout=10)) as conn:
                    req_raw = json.dumps({'model': 'nemochonk-nano-hyperflare', 'max_tokens': 8192, 'messages': [{'role': 'user', 'content': 'hi'}]}).encode('utf-8')
                    conn.request('POST', '/v1/chat/completions', body=req_raw, headers={'Content-Type': 'application/json'})
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.getheader('X-Flare-Policy-Attempts'), '1')
                        self.assertEqual(resp.getheader('X-Flare-Policy-Retried'), 'false')
                        data = json.loads(resp.read())
                        self.assertEqual(data['choices'][0]['finish_reason'], 'stop')
                self.assertEqual(len(recorded_chat), 1)
                self.assertEqual(recorded_chat[0]['thinking_token_budget'], 7168)

                recorded_chat.clear()
                with closing(HTTPConnection('127.0.0.1', proxy_port, timeout=10)) as conn:
                    req_raw = json.dumps({'model': 'nemochonk-nano-hyperflare', 'max_tokens': 8192, 'thinking_token_budget': 1500, 'messages': []}).encode('utf-8')
                    conn.request('POST', '/v1/chat/completions', body=req_raw, headers={'Content-Type': 'application/json'})
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        resp.read()
                self.assertEqual(recorded_chat[0]['thinking_token_budget'], 1500)

                recorded_chat.clear()
                with closing(HTTPConnection('127.0.0.1', proxy_port, timeout=10)) as conn:
                    req_raw = json.dumps({'model': 'nemochonk-nano-hyperflare', 'max_tokens': 8192, 'reasoning_effort': 'none', 'messages': []}).encode('utf-8')
                    conn.request('POST', '/v1/chat/completions', body=req_raw, headers={'Content-Type': 'application/json'})
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        resp.read()
                self.assertNotIn('thinking_token_budget', recorded_chat[0])

                recorded_chat.clear()
                mode['truncate_below'] = 10000
                with closing(HTTPConnection('127.0.0.1', proxy_port, timeout=10)) as conn:
                    req_raw = json.dumps({'model': 'nemochonk-nano-hyperflare', 'max_tokens': 4096, 'messages': []}).encode('utf-8')
                    conn.request('POST', '/v1/chat/completions', body=req_raw, headers={'Content-Type': 'application/json'})
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        self.assertEqual(resp.getheader('X-Flare-Policy-Attempts'), '2')
                        self.assertEqual(resp.getheader('X-Flare-Policy-Retried'), 'true')
                        rescued = json.loads(resp.read())
                        self.assertEqual(rescued['choices'][0]['finish_reason'], 'stop')
                        self.assertEqual(rescued['choices'][0]['message']['content'], 'rescued-ok')
                self.assertEqual([(c['max_tokens'], c['thinking_token_budget']) for c in recorded_chat], [(4096, 3584), (16384, 14336)])
                mode['truncate_below'] = 0

                for chunked in (False, True):
                    with self.subTest(chunked_sse=chunked):
                        recorded_chat.clear()
                        first_chunk_seen.clear()
                        mode['chunked_sse'] = chunked
                        with closing(HTTPConnection('127.0.0.1', proxy_port, timeout=10)) as conn:
                            req_raw = json.dumps({'model': 'nemochonk-nano-hyperflare', 'max_tokens': 4096, 'stream': True, 'messages': []}).encode('utf-8')
                            conn.request('POST', '/v1/chat/completions', body=req_raw, headers={'Content-Type': 'application/json'})
                            with conn.getresponse() as resp:
                                self.assertEqual(resp.status, 200)
                                self.assertEqual(resp.getheader('Content-Type'), 'text/event-stream')
                                self.assertEqual(resp.getheader('Cache-Control'), 'no-cache')
                                first_line = resp.readline()
                                self.assertEqual(first_line, b'data: {"delta":"chunk-1"}\n')
                                first_chunk_seen.set()
                                rest = resp.read()
                                self.assertIn(b'data: {"delta":"chunk-2"}\n\ndata: [DONE]\n\n', rest)
                        self.assertEqual(recorded_chat[0]['thinking_token_budget'], 3584)

            with rp.start_proxy(port=0, upstream_port=up_port, auto_budget=False, retry_max_tokens=0) as raw_proxy:
                recorded_chat.clear()
                with closing(HTTPConnection('127.0.0.1', raw_proxy.port, timeout=10)) as conn:
                    req_raw = json.dumps({'model': 'nemochonk-nano-hyperflare', 'max_tokens': 4096, 'messages': []}).encode('utf-8')
                    conn.request('POST', '/v1/chat/completions', body=req_raw, headers={'Content-Type': 'application/json'})
                    with conn.getresponse() as resp:
                        self.assertEqual(resp.status, 200)
                        resp.read()
                self.assertNotIn('thinking_token_budget', recorded_chat[0])

            upstream.shutdown()

    def test_cli_flags_defaults_and_validation(self) -> None:
        parser = rp.build_parser()
        defaults = parser.parse_args([])
        self.assertEqual(defaults.upstream_port, 8888)
        self.assertEqual(defaults.port, 8889)
        self.assertEqual(defaults.ratio, 0.875)
        self.assertEqual(defaults.min_answer_tokens, 256)
        self.assertFalse(defaults.auto_budget)
        self.assertEqual(defaults.retry_max_tokens, 16384)
        with rp.start_proxy(port=0, upstream_port=8888) as proxy:
            self.assertEqual((proxy.auto_budget, proxy.retry_max_tokens), (False, 16384))

        custom = parser.parse_args([
            '--upstream-port', '9000',
            '--port', '9001',
            '--ratio', '0.75',
            '--min-answer-tokens', '512',
            '--auto-budget',
            '--retry-max-tokens', '0',
        ])
        self.assertEqual(
            (custom.upstream_port, custom.port, custom.ratio, custom.min_answer_tokens, custom.auto_budget, custom.retry_max_tokens),
            (9000, 9001, 0.75, 512, True, 0),
        )

        script = Path(rp.__file__).resolve()
        bad = subprocess.run(
            [sys.executable, '-EBs', str(script), '--ratio', '1.5'],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn('ratio', bad.stderr)


if __name__ == '__main__':
    unittest.main()
