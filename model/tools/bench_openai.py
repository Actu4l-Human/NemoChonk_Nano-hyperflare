#!/usr/bin/env python3
"""Measure any OpenAI-compatible chat server with the bench_load tasks, using streaming and usage only.

Use it to compare Flare with another engine on identical prompts, seeds and sampling. Total tok/s divides
completion tokens, including reasoning, by the wall time from the first request to the last reply.
Decode tok/s spans the first to the last streamed event of a request and excludes the first token.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection, HTTPException
import json
from pathlib import Path
import secrets
from statistics import median
import time
from urllib.parse import urlsplit

import nemochonk_bench as bench
from bench_load import CASES

SAMPLING = {k: v for k, v in bench.PARAMS.items() if k not in ('model', 'stream')}
LEVELS = (1, 2, 4, 8, 16)


def parse_stream(events):
    """Fold (seconds, SSE line) pairs into answer text, finish reason, usage and token event times."""
    content, finish, usage, times = [], None, None, []
    for at, line in events:
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if data == '[DONE]':
            break
        chunk = json.loads(data)
        usage = chunk.get('usage') or usage
        for choice in chunk.get('choices') or ():
            delta = choice.get('delta') or {}
            text = delta.get('content')
            if text:
                content.append(text)
            if text or delta.get('reasoning_content') or delta.get('reasoning'):
                times.append(at)
            finish = choice.get('finish_reason') or finish
    return ''.join(content), finish, usage, times


def score(parsed, expected, start):
    text, finish, usage, times = parsed
    row = {'errors': []}
    if finish != 'stop':
        row['errors'].append('truncated' if finish == 'length' else 'unexpected_finish')
    if not bench.correct(text, expected):
        row['errors'].append('wrong_answer')
    try:
        row['prompt_tokens'] = bench.count(usage, 'prompt_tokens')
        row['predicted_n'] = bench.count(usage, 'completion_tokens')
        details = usage.get('prompt_tokens_details') or {}
        row['cache_n'] = bench.count(details, 'cached_tokens') if 'cached_tokens' in details else 0
        reasoning = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
        if reasoning is not None:
            row['reasoning_tokens'] = bench.count(usage['completion_tokens_details'], 'reasoning_tokens')
    except (KeyError, TypeError, ValueError, AttributeError):
        row['errors'].append('invalid_usage')
        return row
    if not times or not row['predicted_n']:
        row['errors'].append('empty_completion')
        return row
    row['ttft_ms'] = (times[0] - start) * 1000
    if row['predicted_n'] > 1 and times[-1] > times[0]:
        row['decode_tps'] = (row['predicted_n'] - 1) / (times[-1] - times[0])
    return row


def request(url, body, expected):
    parts = urlsplit(url)
    start = time.monotonic()
    try:
        with closing(HTTPConnection(parts.hostname, parts.port or 80, timeout=1200)) as conn:
            conn.request('POST', parts.path.rstrip('/') + '/v1/chat/completions', body,
                         {'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
            with conn.getresponse() as response:
                if response.status != 200:
                    return {'errors': ['http'], 'status': response.status}
                events = [(time.monotonic(), raw.decode().rstrip('\r\n')) for raw in response]
    except (OSError, HTTPException):
        return {'errors': ['transport']}
    try:
        row = score(parse_stream(events), expected, start)
    except (ValueError, TypeError, AttributeError, KeyError):
        row = {'errors': ['invalid_response']}
    row['wall_ms'] = (events[-1][0] - start) * 1000 if events else 0.0
    return row


def measure(url, model, clients, round_id, *, effort='low'):
    def worker(index):
        rows = []
        for offset in range(len(CASES)):
            case = CASES[(index + offset) % len(CASES)]
            prompt, expected = bench.task(case)
            seed = 100000 * round_id + 1000 * clients + 10 * index + offset
            body = json.dumps(dict(SAMPLING, model=model, stream=True, stream_options={'include_usage': True},
                                   reasoning_effort=effort, seed=seed, cache_salt=secrets.token_hex(8),
                                   messages=[dict(role='user', content=prompt)])).encode()
            start = time.monotonic()
            row = request(url, body, expected)
            row.update(case=case, seed=seed, thread=index, start=start, end=time.monotonic())
            rows.append(row)
        return rows

    begin = time.monotonic()
    with ThreadPoolExecutor(clients) as pool:
        streams = list(pool.map(worker, range(clients)))
    wall = time.monotonic() - begin
    rows = [r for stream in streams for r in stream]
    overlap = max(s[0]['start'] for s in streams) < min(s[0]['end'] for s in streams)
    valid = overlap and all(r.get('cache_n') == 0 and set(r['errors']) <= {'truncated', 'wrong_answer'} for r in rows)
    correct = sum(not r['errors'] for r in rows)
    result = dict(round=round_id, level=clients, wall_s=wall, requests=len(rows), correct=correct,
                  valid=valid, overlap=overlap, rows=rows)
    if valid:
        generated = sum(r['predicted_n'] for r in rows)
        rates = [r['decode_tps'] for r in rows if 'decode_tps' in r]
        result.update(generated=generated, aggregate_tps=generated / wall, correct_per_min=60 * correct / wall,
                      decode_tps_median=median(rates) if rates else None,
                      ttft_ms_median=median(r['ttft_ms'] for r in rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Each client sends four requests per level. '
                                     'Levels alternate order by round. Change --round for a new seed set.')
    parser.add_argument('--url', default='http://127.0.0.1:8888', help='Server base URL without /v1')
    parser.add_argument('--model', required=True, help='Served model name')
    parser.add_argument('--clients', type=int, nargs='+', required=True, choices=LEVELS)
    parser.add_argument('--round', type=int, default=0)
    parser.add_argument('--effort', choices=('none', 'low', 'high', 'max'), default='low')
    parser.add_argument('--label', default='', help='Label to save verbatim')
    parser.add_argument('--receipt', type=Path, required=True, help='New JSON file')
    args = parser.parse_args()
    if urlsplit(args.url).scheme != 'http' or not 0 <= args.round <= 42949:
        parser.error('url must be http:// and round must be 0..42949')
    levels = args.clients if args.round % 2 == 0 else args.clients[::-1]
    with args.receipt.open('x', encoding='utf-8') as output:
        results = [measure(args.url, args.model, n, args.round, effort=args.effort) for n in levels]
        params = dict(SAMPLING, model=args.model, reasoning_effort=args.effort)
        print(json.dumps(dict(label=args.label, params=params, levels=results), indent=2, allow_nan=False),
              file=output)
    for r in results:
        print(json.dumps({k: v for k, v in r.items() if k != 'rows'}, allow_nan=False))
    return int(not all(r['valid'] for r in results))


if __name__ == '__main__':
    raise SystemExit(main())
