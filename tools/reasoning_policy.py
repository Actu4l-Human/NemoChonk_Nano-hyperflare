#!/usr/bin/env python3
"""Proportional thinking-budget policy, length-truncation retry, and loopback HTTP gateway."""
from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
from typing import Any
import re
from urllib.parse import urlsplit

MAX_BODY_BYTES = 64 * 1024 * 1024
_HEX_RE = re.compile(rb'\A[0-9a-fA-F]+\Z')
_DEC_RE = re.compile(r'\A[0-9]+\Z')

_HOP_HEADERS = frozenset({
    'connection',
    'keep-alive',
    'proxy-authenticate',
    'proxy-authorization',
    'te',
    'trailers',
    'transfer-encoding',
    'upgrade',
})


def _validate_policy_params(ratio: float, min_answer_tokens: int) -> None:
    if type(ratio) not in (float, int) or not math.isfinite(ratio) or not (0.0 < ratio < 1.0):
        raise ValueError('ratio must satisfy 0.0 < ratio < 1.0')
    if type(min_answer_tokens) is not int or min_answer_tokens < 1:
        raise ValueError('min_answer_tokens must be an integer >= 1')


def _validate_port(port: int, *, allow_zero: bool, name: str) -> int:
    low = 0 if allow_zero else 1
    if type(port) is not int or not (low <= port <= 65535):
        raise ValueError(f'{name} must be an integer in {low}..65535')
    return port


def _extract_limit(payload: Mapping[str, Any]) -> tuple[str | None, int | None]:
    if 'max_tokens' in payload and payload['max_tokens'] is not None:
        raw = payload['max_tokens']
        return ('max_tokens', raw) if type(raw) is int and raw >= 1 else (None, None)
    if 'max_completion_tokens' in payload and payload['max_completion_tokens'] is not None:
        raw = payload['max_completion_tokens']
        return ('max_completion_tokens', raw) if type(raw) is int and raw >= 1 else (None, None)
    return (None, None)


def _extract_usage(reply: Mapping[str, Any]) -> tuple[int, int, int]:
    usage = reply.get('usage')
    if not isinstance(usage, Mapping):
        return (0, 0, 0)
    prompt = usage.get('prompt_tokens')
    completion = usage.get('completion_tokens')
    details = usage.get('completion_tokens_details')
    reasoning = details.get('reasoning_tokens') if isinstance(details, Mapping) else 0
    return (
        prompt if type(prompt) is int and prompt >= 0 else 0,
        completion if type(completion) is int and completion >= 0 else 0,
        reasoning if type(reasoning) is int and reasoning >= 0 else 0,
    )


def _extract_finish(reply: Mapping[str, Any]) -> Any:
    choices = reply.get('choices')
    if isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)) and choices:
        first = choices[0]
        if isinstance(first, Mapping):
            return first.get('finish_reason')
    return None


def proportional_budget(
    max_tokens: int,
    *,
    ratio: float = 0.875,
    min_answer_tokens: int = 256,
) -> int | None:
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError('max_tokens must be an integer >= 1')
    _validate_policy_params(ratio, min_answer_tokens)
    if max_tokens <= min_answer_tokens:
        return None
    budget = min(max_tokens - min_answer_tokens, int(max_tokens * ratio))
    return budget if budget >= 1 else None


def apply_policy(
    payload: Mapping[str, Any],
    *,
    ratio: float = 0.875,
    min_answer_tokens: int = 256,
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError('payload must be a mapping')
    _validate_policy_params(ratio, min_answer_tokens)
    out = dict(payload)
    if payload.get('thinking_token_budget') is not None or payload.get('reasoning_effort') == 'none':
        return out
    _, limit = _extract_limit(payload)
    if limit is not None:
        budget = proportional_budget(limit, ratio=ratio, min_answer_tokens=min_answer_tokens)
        if budget is not None:
            out['thinking_token_budget'] = budget
    return out


def complete_with_policy(
    send_fn: Callable[[dict[str, Any]], Mapping[str, Any]],
    payload: Mapping[str, Any],
    *,
    auto_budget: bool = True,
    ratio: float = 0.875,
    min_answer_tokens: int = 256,
    retry_max_tokens: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if not isinstance(payload, Mapping):
        raise TypeError('payload must be a mapping')
    if type(auto_budget) is not bool:
        raise ValueError('auto_budget must be a bool')
    if type(retry_max_tokens) is not int or retry_max_tokens < 0:
        raise ValueError('retry_max_tokens must be an integer >= 0')
    _validate_policy_params(ratio, min_answer_tokens)

    req1 = apply_policy(payload, ratio=ratio, min_answer_tokens=min_answer_tokens) if auto_budget else dict(payload)
    budget1 = req1.get('thinking_token_budget')
    is_stream = bool(req1.get('stream'))
    raw_reply1 = send_fn(req1)
    reply1 = raw_reply1 if isinstance(raw_reply1, dict) else dict(raw_reply1)
    p1, c1, r1 = _extract_usage(reply1)
    finish1 = _extract_finish(reply1)

    limit_key, cur_limit = _extract_limit(payload)
    if (
        not is_stream
        and finish1 == 'length'
        and limit_key is not None
        and cur_limit is not None
        and retry_max_tokens > cur_limit
    ):
        retry_base = dict(payload)
        retry_base[limit_key] = retry_max_tokens
        if isinstance(retry_base.get('cache_salt'), str) and retry_base['cache_salt']:
            retry_base['cache_salt'] = f"{retry_base['cache_salt']}-retry"
        explicit_budget = payload.get('thinking_token_budget')
        if explicit_budget is not None and not (type(explicit_budget) is int and 0 <= explicit_budget < retry_max_tokens):
            retry_base.pop('thinking_token_budget', None)
        req2 = apply_policy(retry_base, ratio=ratio, min_answer_tokens=min_answer_tokens) if auto_budget else retry_base
        budget2 = req2.get('thinking_token_budget')
        raw_reply2 = send_fn(req2)
        reply2 = raw_reply2 if isinstance(raw_reply2, dict) else dict(raw_reply2)
        p2, c2, r2 = _extract_usage(reply2)
        finish2 = _extract_finish(reply2)
        meta = {
            'attempts': 2,
            'retried': True,
            'initial_finish': 'length',
            'final_finish': finish2,
            'injected_budgets': [budget1, budget2],
            'total_prompt_tokens': p1 + p2,
            'total_completion_tokens': c1 + c2,
            'total_reasoning_tokens': r1 + r2,
        }
        return (reply2, meta)

    meta = {
        'attempts': 1,
        'retried': False,
        'initial_finish': finish1,
        'final_finish': finish1,
        'injected_budgets': [budget1],
        'total_prompt_tokens': p1,
        'total_completion_tokens': c1,
        'total_reasoning_tokens': r1,
    }
    return (reply1, meta)


class _UpstreamResponseError(Exception):
    def __init__(self, status: int, reason: str, headers: list[tuple[str, str]], body: bytes) -> None:
        super().__init__(f'HTTP {status} {reason}')
        self.status = status
        self.reason = reason
        self.headers = headers
        self.body = body


class _PolicyProxyHandler(BaseHTTPRequestHandler):
    server: PolicyProxyServer

    def setup(self) -> None:
        self.timeout = self.server.timeout
        super().setup()

    def log_message(self, fmt: str, *args: object) -> None:
        return

    def _check_origin_form(self) -> bool:
        parts = self.requestline.split()
        target = parts[1] if len(parts) >= 2 else self.path
        if not target.startswith('/') or target.startswith('//'):
            self._send_json_error(400, 'expected HTTP origin-form request target')
            return False
        return True

    def _read_body(self) -> bytes:
        te_list = self.headers.get_all('Transfer-Encoding') or []
        cl_list = self.headers.get_all('Content-Length') or []
        if te_list and cl_list:
            raise ValueError('conflicting Transfer-Encoding and Content-Length headers')
        if te_list:
            tokens = [tok.strip().lower() for hdr in te_list for tok in hdr.split(',') if tok.strip()]
            if tokens != ['chunked']:
                raise ValueError('unsupported Transfer-Encoding')
            chunks: list[bytes] = []
            total = 0
            while True:
                line = self.rfile.readline(65536)
                if not line.endswith(b'\n'):
                    raise ValueError('incomplete chunked size line')
                size_tok = line.split(b';', 1)[0].strip()
                if not _HEX_RE.match(size_tok):
                    raise ValueError('invalid hex chunk size')
                size = int(size_tok, 16)
                if size == 0:
                    while True:
                        trailer = self.rfile.readline(65536)
                        if not trailer:
                            raise ValueError('unterminated chunked trailers')
                        if trailer in (b'\r\n', b'\n'):
                            break
                    break
                total += size
                if total > MAX_BODY_BYTES:
                    raise OverflowError('request body exceeds 64 MiB limit')
                chunk = self.rfile.read(size)
                if len(chunk) != size or self.rfile.read(2) != b'\r\n':
                    raise ValueError('malformed chunked body')
                chunks.append(chunk)
            return b''.join(chunks)
        if not cl_list:
            return b''
        if len(cl_list) != 1:
            raise ValueError('multiple Content-Length headers')
        raw_len = cl_list[0].strip()
        if not _DEC_RE.match(raw_len):
            raise ValueError('invalid Content-Length')
        length = int(raw_len)
        if length > MAX_BODY_BYTES:
            raise OverflowError('request body exceeds 64 MiB limit')
        if length == 0:
            return b''
        data = self.rfile.read(length)
        if len(data) != length:
            raise ValueError('truncated request body')
        return data

    def _forward_headers(self, *, drop_accept_encoding: bool = False) -> dict[str, str]:
        skip = _HOP_HEADERS | {'host', 'content-length'}
        if drop_accept_encoding:
            skip = skip | {'accept-encoding'}
        return {k: v for k, v in self.headers.items() if k.lower() not in skip}

    def _send_json_error(self, status: int, message: str) -> None:
        raw = json.dumps({'error': {'message': message}}).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _write_buffered_response(
        self,
        status: int,
        reason: str,
        headers: Sequence[tuple[str, str]],
        body: bytes,
        *,
        extra_headers: Sequence[tuple[str, str]] = (),
    ) -> None:
        self.send_response(status, reason)
        skip = _HOP_HEADERS | {'content-length'}
        for key, value in headers:
            if key.lower() not in skip:
                self.send_header(key, value)
        for key, value in extra_headers:
            self.send_header(key, value)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _forward_transparent(self, method: str, body: bytes | None) -> None:
        headers = self._forward_headers()
        if body is not None:
            headers['Content-Length'] = str(len(body))
        try:
            with closing(HTTPConnection('127.0.0.1', self.server.upstream_port, timeout=self.server.timeout)) as conn:
                conn.request(method, self.path, body=body, headers=headers)
                with conn.getresponse() as resp:
                    resp_body = resp.read()
                    resp_status = resp.status
                    resp_reason = resp.reason
                    resp_headers = resp.getheaders()
        except (OSError, HTTPException) as exc:
            self._send_json_error(502, f'upstream unavailable: {exc}')
            return
        try:
            self._write_buffered_response(resp_status, resp_reason, resp_headers, resp_body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _handle_chat_stream(self, payload: Mapping[str, Any]) -> None:
        out_payload = (
            apply_policy(payload, ratio=self.server.ratio, min_answer_tokens=self.server.min_answer_tokens)
            if self.server.auto_budget
            else dict(payload)
        )
        encoded = json.dumps(out_payload).encode('utf-8')
        headers = self._forward_headers()
        headers['Content-Type'] = 'application/json'
        headers['Content-Length'] = str(len(encoded))
        headers_sent = False
        try:
            with closing(HTTPConnection('127.0.0.1', self.server.upstream_port, timeout=self.server.timeout)) as conn:
                conn.request('POST', self.path, body=encoded, headers=headers)
                with conn.getresponse() as resp:
                    self.send_response(resp.status, resp.reason)
                    for key, value in resp.getheaders():
                        if key.lower() not in _HOP_HEADERS:
                            self.send_header(key, value)
                    headers_sent = True
                    self.end_headers()
                    while True:
                        chunk = resp.read1(4096) if hasattr(resp, 'read1') else resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return
        except (OSError, HTTPException) as exc:
            if not headers_sent:
                self._send_json_error(502, f'upstream unavailable: {exc}')

    def _handle_chat_sync(self, payload: Mapping[str, Any]) -> None:
        base_headers = self._forward_headers(drop_accept_encoding=True)

        def send_upstream(req_payload: dict[str, Any]) -> dict[str, Any]:
            encoded = json.dumps(req_payload).encode('utf-8')
            req_headers = dict(base_headers)
            req_headers['Content-Type'] = 'application/json'
            req_headers['Content-Length'] = str(len(encoded))
            with closing(HTTPConnection('127.0.0.1', self.server.upstream_port, timeout=self.server.timeout)) as conn:
                conn.request('POST', self.path, body=encoded, headers=req_headers)
                with conn.getresponse() as resp:
                    raw = resp.read()
                    if resp.status != 200:
                        raise _UpstreamResponseError(resp.status, resp.reason, resp.getheaders(), raw)
            try:
                decoded = json.loads(raw.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise _UpstreamResponseError(502, 'Bad Gateway', [('Content-Type', 'text/plain; charset=utf-8')], str(exc).encode('utf-8')) from exc
            if not isinstance(decoded, dict):
                raise _UpstreamResponseError(502, 'Bad Gateway', [('Content-Type', 'application/json')], raw)
            return decoded

        try:
            reply, meta = complete_with_policy(
                send_upstream,
                payload,
                auto_budget=self.server.auto_budget,
                ratio=self.server.ratio,
                min_answer_tokens=self.server.min_answer_tokens,
                retry_max_tokens=self.server.retry_max_tokens,
            )
        except _UpstreamResponseError as exc:
            try:
                self._write_buffered_response(exc.status, exc.reason, exc.headers, exc.body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        except (OSError, HTTPException) as exc:
            self._send_json_error(502, f'upstream unavailable: {exc}')
            return

        out_raw = json.dumps(reply).encode('utf-8')
        try:
            self._write_buffered_response(
                200,
                'OK',
                [('Content-Type', 'application/json')],
                out_raw,
                extra_headers=[
                    ('X-Flare-Policy-Attempts', str(meta['attempts'])),
                    ('X-Flare-Policy-Retried', 'true' if meta['retried'] else 'false'),
                ],
            )
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:
        if not self._check_origin_form():
            return
        self._forward_transparent('GET', None)

    def do_POST(self) -> None:
        if not self._check_origin_form():
            return
        try:
            raw_body = self._read_body()
        except OverflowError as exc:
            self._send_json_error(413, str(exc))
            return
        except ValueError as exc:
            self._send_json_error(400, str(exc))
            return

        if urlsplit(self.path).path == '/v1/chat/completions':
            try:
                parsed = json.loads(raw_body.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError):
                parsed = None
            if isinstance(parsed, dict):
                if parsed.get('stream'):
                    self._handle_chat_stream(parsed)
                else:
                    self._handle_chat_sync(parsed)
                return

        self._forward_transparent('POST', raw_body)


class PolicyProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        port: int | tuple[str, int] = 8889,
        upstream_port: int = 8888,
        *,
        auto_budget: bool = False,
        ratio: float = 0.875,
        min_answer_tokens: int = 256,
        retry_max_tokens: int = 16384,
        timeout: float = 3600.0,
    ) -> None:
        if isinstance(port, tuple):
            if len(port) != 2 or port[0] != '127.0.0.1':
                raise ValueError('PolicyProxyServer binds strictly to 127.0.0.1')
            bind_port = _validate_port(port[1], allow_zero=True, name='port')
        else:
            bind_port = _validate_port(port, allow_zero=True, name='port')
        up_port = _validate_port(upstream_port, allow_zero=False, name='upstream_port')
        if bind_port != 0 and bind_port == up_port:
            raise ValueError('port and upstream_port must differ')
        if type(auto_budget) is not bool:
            raise ValueError('auto_budget must be a bool')
        if type(retry_max_tokens) is not int or retry_max_tokens < 0:
            raise ValueError('retry_max_tokens must be an integer >= 0')
        if type(timeout) not in (float, int) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('timeout must be a positive finite number')
        _validate_policy_params(ratio, min_answer_tokens)

        self.upstream_port = up_port
        self.auto_budget = auto_budget
        self.ratio = ratio
        self.min_answer_tokens = min_answer_tokens
        self.retry_max_tokens = retry_max_tokens
        self.timeout = float(timeout)
        self._thread: threading.Thread | None = None
        super().__init__(('127.0.0.1', bind_port), _PolicyProxyHandler)
        if self.server_port == self.upstream_port:
            self.server_close()
            raise ValueError('bound ephemeral port collided with upstream_port')

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    def stop(self) -> None:
        if self._thread is not None and self._thread.is_alive() and threading.current_thread() is not self._thread:
            self.shutdown()
            self._thread.join(timeout=5.0)
        self.server_close()

    def __exit__(self, *args: object) -> None:
        self.stop()


def start_proxy(
    port: int = 8889,
    upstream_port: int = 8888,
    *,
    auto_budget: bool = False,
    ratio: float = 0.875,
    min_answer_tokens: int = 256,
    retry_max_tokens: int = 16384,
    timeout: float = 3600.0,
) -> PolicyProxyServer:
    server = PolicyProxyServer(
        port=port,
        upstream_port=upstream_port,
        auto_budget=auto_budget,
        ratio=ratio,
        min_answer_tokens=min_answer_tokens,
        retry_max_tokens=retry_max_tokens,
        timeout=timeout,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    server._thread = thread
    thread.start()
    return server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-port', type=int, default=8888, help='Upstream Flare port on 127.0.0.1 (default: 8888)')
    parser.add_argument('--port', type=int, default=8889, help='Loopback listen port on 127.0.0.1 (default: 8889)')
    parser.add_argument('--ratio', type=float, default=0.875, help='Proportional thinking budget ratio in (0, 1) (default: 0.875)')
    parser.add_argument('--min-answer-tokens', type=int, default=256, help='Minimum reserved answer tokens (default: 256)')
    parser.add_argument('--auto-budget', action='store_true', help='Inject a proportional thinking_token_budget (default: off)')
    parser.add_argument('--retry-max-tokens', type=int, default=16384, help='Max tokens for single length-truncation retry; 0 disables (default: 16384)')
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        server = PolicyProxyServer(
            port=args.port,
            upstream_port=args.upstream_port,
            auto_budget=args.auto_budget,
            ratio=args.ratio,
            min_answer_tokens=args.min_answer_tokens,
            retry_max_tokens=args.retry_max_tokens,
        )
    except ValueError as exc:
        parser.error(str(exc))
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
