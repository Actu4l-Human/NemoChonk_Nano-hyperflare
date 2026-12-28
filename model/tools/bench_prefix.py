"""Shared-system-prompt prefix checkpointing benchmark (serial TTFT and concurrent bursts)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import random
import secrets
import statistics
import time

import nemochonk_bench as bench

EFFORTS = ('none', 'low', 'high', 'max')


def locker_directory(records: int, *, seed: int = 9000) -> tuple[str, list[int]]:
    if type(records) is not int or records < 16:
        raise ValueError('records must be an integer >= 16')
    codes = random.Random(seed + records).sample(range(10_000_000, 100_000_000), records)
    lines = ['Reference locker directory. Answer user lookup questions with only the exact eight-digit code.']
    lines.extend(f'Locker {idx:06d}: {code}' for idx, code in enumerate(codes))
    return '\n'.join(lines), codes


def distinct_targets(records: int, count: int) -> list[int]:
    if count < 1 or count >= records:
        raise ValueError(f'warm query count {count} must lie in 1..{records - 1}')
    # Locker 0 is reserved exclusively for the cold seed turn so warm turns never hit a full-request duplicate.
    step = (records - 1) / (count + 1)
    chosen: list[int] = []
    used = {0}
    for i in range(1, count + 1):
        cand = max(1, min(records - 1, round(i * step)))
        while cand in used:
            cand = 1 if cand + 1 >= records else cand + 1
        used.add(cand)
        chosen.append(cand)
    return chosen


def _summary(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        'median': round(statistics.median(values), 2),
        'min': round(min(values), 2),
        'max': round(max(values), 2),
    }


def _check_server_concurrency(port: int, concurrency: int) -> None:
    with closing(HTTPConnection('127.0.0.1', port, timeout=15)) as conn:
        conn.request('GET', '/v1/models')
        with conn.getresponse() as resp:
            if resp.status != 200:
                raise RuntimeError(f'/v1/models returned HTTP {resp.status}')
            cards = json.loads(resp.read())['data']
    card = next((c for c in cards if c.get('id') == bench.MODEL), None)
    if card is None:
        raise RuntimeError(f'Unexpected served model list: {[c.get("id") for c in cards]}')
    max_conc = (card.get('flare') or {}).get('max_concurrency') or 1
    if max_conc < concurrency:
        raise RuntimeError(f'Server max_concurrency ({max_conc}) is below requested concurrency {concurrency}')


def _validate_prefix_args(
    *,
    records: int,
    warm_queries: int,
    concurrency: int,
    effort: str,
    max_tokens: int,
    salt: str | None,
) -> str:
    if type(records) is not int or records < 16:
        raise ValueError('records must be an integer >= 16')
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError('concurrency must be positive')
    if type(warm_queries) is not int or not concurrency <= warm_queries < records:
        raise ValueError(f'warm_queries ({warm_queries}) must lie in {concurrency}..{records - 1}')
    if effort not in EFFORTS:
        raise ValueError(f'unsupported effort: {effort!r}')
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError('max_tokens must be positive')
    active_salt = secrets.token_hex(8) if salt is None else salt
    if not isinstance(active_salt, str) or not active_salt.strip():
        raise ValueError('salt must be non-empty')
    return active_salt


def measure_prefix(
    port: int,
    *,
    records: int = 1360,
    warm_queries: int = 5,
    concurrency: int = 1,
    effort: str = 'low',
    max_tokens: int = 512,
    salt: str | None = None,
    seed: int = 700,
    require_warm_hits: bool = True,
) -> dict:
    active_salt = _validate_prefix_args(
        records=records,
        warm_queries=warm_queries,
        concurrency=concurrency,
        effort=effort,
        max_tokens=max_tokens,
        salt=salt,
    )

    system_doc, codes = locker_directory(records)
    targets = [0, *distinct_targets(records, warm_queries)]

    def query_turn(turn_and_locker: tuple[int, int]) -> dict:
        turn, idx = turn_and_locker
        question = f'Return only the eight-digit code for locker {idx:06d}.'
        payload = dict(
            bench.PARAMS,
            reasoning_effort=effort,
            max_tokens=max_tokens,
            seed=seed + turn,
            cache_salt=active_salt,
            messages=[
                dict(role='system', content=system_doc),
                dict(role='user', content=question),
            ],
        )
        started = time.monotonic()
        row = bench.request(port, json.dumps(payload).encode('utf-8'), str(codes[idx]))
        ended = time.monotonic()
        row.update(
            turn=turn,
            warmup=(turn == 0),
            locker=idx,
            records=records,
            started=started,
            ended=ended,
        )
        return row

    cold = query_turn((0, targets[0]))
    warm_pairs = list(enumerate(targets[1:], 1))
    burst_start = time.monotonic()
    if concurrency == 1:
        warm_rows = [query_turn(pair) for pair in warm_pairs]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            warm_rows = list(pool.map(query_turn, warm_pairs))
    burst_wall_s = time.monotonic() - burst_start

    overlap = True
    if concurrency > 1:
        wave = warm_rows[:concurrency]
        overlap = max(r['started'] for r in wave) < min(r['ended'] for r in wave)

    all_rows = [cold, *warm_rows]
    for row in all_rows:
        row.pop('started', None)
        row.pop('ended', None)

    has_timings = all('cache_n' in r and 'prompt_n' in r and 'prompt_ms' in r for r in all_rows)
    cold_uncontaminated = cold.get('cache_n') == 0
    min_prefix_tokens = max(1, (cold.get('prompt_tokens') or 2) // 2)
    warm_hits = sum(r.get('cache_n', 0) >= min_prefix_tokens for r in warm_rows)
    warm_correct = sum(not r['errors'] for r in warm_rows)
    hits_ok = (warm_hits == len(warm_rows)) if require_warm_hits else True
    valid = (
        has_timings
        and not cold['errors']
        and cold_uncontaminated
        and warm_correct == len(warm_rows)
        and all(r.get('prompt_n', 0) > 0 for r in all_rows)
        and overlap
        and hits_ok
    )
    return {
        'records': records,
        'concurrency': concurrency,
        'effort': effort,
        'warm_queries': len(warm_rows),
        'warm_hits': warm_hits,
        'warm_correct': warm_correct,
        'cold_correct': not cold['errors'],
        'cold_cache_n': cold.get('cache_n'),
        'cold_prompt_tokens': cold.get('prompt_tokens'),
        'cold_prompt_ms': round(cold['prompt_ms'], 2) if 'prompt_ms' in cold else None,
        'cold_wall_ms': round(cold['wall_ms'], 2),
        'warm_cache_n_median': int(statistics.median(r['cache_n'] for r in warm_rows)) if has_timings else None,
        'warm_uncached_prompt_n_median': int(statistics.median(r['prompt_n'] for r in warm_rows)) if has_timings else None,
        'warm_prompt_ms': _summary([r['prompt_ms'] for r in warm_rows if 'prompt_ms' in r]),
        'warm_wall_ms': _summary([r['wall_ms'] for r in warm_rows]),
        'burst_wall_s': round(burst_wall_s, 4),
        'warm_queries_per_min': round(60 * warm_correct / burst_wall_s, 2),
        'overlap': overlap,
        'valid': valid,
        'rows': all_rows,
    }


def main() -> int:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description='Benchmark shared-system-prompt prefix reuse on Flare.')
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--records', type=int, default=1360, help='locker lines in shared system prompt (1360 ~ 15K tok)')
    parser.add_argument('--warm-queries', type=int, default=5, help='distinct warm lookup queries after the cold seed')
    parser.add_argument('--concurrency', type=int, choices=(1, 2, 4), default=1)
    parser.add_argument('--effort', choices=EFFORTS, default='low')
    parser.add_argument('--max-tokens', type=int, default=512)
    parser.add_argument('--salt', default=None, help='optional cache salt (defaults to a fresh random 64-bit hex salt)')
    parser.add_argument('--allow-warm-misses', action='store_true',
                        help='keep valid=True when warm turns miss the prefix cache (for baseline comparisons)')
    parser.add_argument('--label', default='')
    parser.add_argument('--receipt', type=Path, help='new JSON receipt file (created exclusively)')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('port must be 1..65535')

    active_salt = _validate_prefix_args(
        records=args.records,
        warm_queries=args.warm_queries,
        concurrency=args.concurrency,
        effort=args.effort,
        max_tokens=args.max_tokens,
        salt=args.salt,
    )
    _check_server_concurrency(args.port, args.concurrency)
    receipt_handle = args.receipt.open('x', encoding='utf-8') if args.receipt else None
    wrote_receipt = False
    try:
        summary = measure_prefix(
            args.port,
            records=args.records,
            warm_queries=args.warm_queries,
            concurrency=args.concurrency,
            effort=args.effort,
            max_tokens=args.max_tokens,
            salt=active_salt,
            require_warm_hits=not args.allow_warm_misses,
        )
        summary['label'] = args.label
        if receipt_handle is not None:
            receipt_handle.write(json.dumps(summary, indent=2, allow_nan=False) + '\n')
            wrote_receipt = True
    finally:
        if receipt_handle is not None:
            receipt_handle.close()
            if not wrote_receipt and args.receipt is not None:
                args.receipt.unlink(missing_ok=True)

    cold_ms = summary['cold_prompt_ms']
    warm_prefill = (summary['warm_prompt_ms'] or {}).get('median')
    warm_wall = (summary['warm_wall_ms'] or {}).get('median')
    print(
        f"cold prefill {cold_ms} ms ({summary['cold_prompt_tokens']} tok, cache_n={summary['cold_cache_n']}) | "
        f"warm hits {summary['warm_hits']}/{summary['warm_queries']} | "
        f"warm prefill median {warm_prefill} ms | warm wall median {warm_wall} ms | "
        f"correct {summary['warm_correct']}/{summary['warm_queries']} (c={args.concurrency})"
    )
    return int(not summary['valid'])


if __name__ == '__main__':
    raise SystemExit(main())
