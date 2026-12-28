#!/usr/bin/env python3
"""Measure a warmed local Flare server with closed-loop clients."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import time

import nemochonk_bench as bench

CASES = ('arithmetic', 'json', 'code', 'retrieval')


def measure(port, clients, round_id, *, effort='low'):
    def worker(index):
        rows = []
        for offset in range(len(CASES)):
            case = CASES[(index + offset) % len(CASES)]
            prompt, expected = bench.task(case)
            seed = 100000 * round_id + 1000 * clients + 10 * index + offset
            body = json.dumps(dict(bench.PARAMS, reasoning_effort=effort, seed=seed,
                                   cache_salt=secrets.token_hex(8), messages=[dict(role='user', content=prompt)])).encode()
            start = time.monotonic()
            row = bench.request(port, body, expected)
            row.update(case=case, seed=seed, thread=index, start=start, end=time.monotonic())
            rows.append(row)
        return rows

    begin = time.monotonic()
    with ThreadPoolExecutor(clients) as pool:
        streams = list(pool.map(worker, range(clients)))
    wall = time.monotonic() - begin
    rows = [r for stream in streams for r in stream]
    overlap = max(stream[0]['start'] for stream in streams) < min(stream[0]['end'] for stream in streams)
    valid = overlap and all(r.get('cache_n') == 0 and set(r['errors']) <= {'truncated', 'wrong_answer'} for r in rows)
    correct = sum(not r['errors'] for r in rows)
    result = dict(round=round_id, level=clients, wall_s=wall, requests=len(rows), correct=correct,
                  valid=valid, overlap=overlap, rows=rows)
    if valid:
        generated = sum(r['predicted_n'] for r in rows)
        result.update(generated=generated, aggregate_tps=generated / wall, correct_per_min=60 * correct / wall)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog='Each client sends four requests. Aggregate tok/s '
        'includes prefill time, reasoning tokens and incorrect responses. Change --round for a new seed set.')
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--clients', type=int, required=True, choices=(1, 2, 4, 8, 16))
    parser.add_argument('--round', type=int, default=0)
    parser.add_argument('--effort', choices=('none', 'low', 'high', 'max'), default='low')
    parser.add_argument('--label', default='', help='Profile label to save verbatim')
    parser.add_argument('--receipt', type=Path, required=True, help='New JSON file')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 0 <= args.round <= 42949:
        parser.error('port must be 1..65535 and round must be 0..42949')
    with args.receipt.open('x', encoding='utf-8') as output:
        result = measure(args.port, args.clients, args.round, effort=args.effort)
        result.update(label=args.label, params=dict(bench.PARAMS, reasoning_effort=args.effort))
        print(json.dumps(result, indent=2, allow_nan=False), file=output)
    print(json.dumps({k: v for k, v in result.items() if k not in ('rows', 'params')}, allow_nan=False))
    return int(not result['valid'] or result['correct'] != result['requests'])


if __name__ == '__main__':
    raise SystemExit(main())
