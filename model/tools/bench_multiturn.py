"""Measure prefix reuse when a client drops earlier reasoning between turns.

Each conversation owns one ledger of locker codes. Turn 1 sends the ledger and asks for one
code. Each later turn resends the history with only the assistant's final answers, as
OpenAI-compatible clients do, and asks for another code. Unrelated single-turn requests
over fresh ledgers run between turns and compete for cache space. Requests run one at a
time. The receipt records reused (cache_n) and processed (prompt_n) prompt tokens per request.
"""
import argparse
import json
import random
import secrets
import statistics
import time
from pathlib import Path

import nemochonk_bench as bench
from qualify import request, sampling

LIMIT = 1024


def ledger(records, seed):
    codes = random.Random(seed).sample(range(10_000_000, 100_000_000), records)
    return '\n'.join(f'Locker {i:07d}: {code}' for i, code in enumerate(codes)), codes


def question(index):
    return f'Return only the eight-digit code for locker {index:07d}.'


def records_for(port, tokens):
    def count(text):
        body = dict(model=bench.MODEL, messages=[dict(role='user', content=text)], max_tokens=LIMIT)
        return request(port, '/tokenize', body)['count']
    per_record = (count(ledger(1000, 1)[0]) - count(ledger(10, 1)[0])) / 990
    return int(tokens / per_record)


def chat(port, params, messages, salt=None):
    body = dict(params, max_tokens=LIMIT, messages=messages)
    if salt:
        body['cache_salt'] = salt
    start = time.monotonic()
    reply = request(port, '/v1/chat/completions', body)
    wall = time.monotonic() - start
    if reply['model'] != bench.MODEL:
        raise ValueError('unexpected model')
    choice, = reply['choices']
    return choice, dict(bench.metrics(reply), wall_s=wall, finish=choice['finish_reason'])


def run(args):
    card, = request(args.port, '/v1/models')['data']
    params = sampling(card, args.seed)
    conv_records = records_for(args.port, args.ledger_tokens)
    cold_records = records_for(args.port, args.cold_tokens)
    rng = random.Random(args.seed)
    rows = []
    for conv in range(args.conversations):
        text, codes = ledger(conv_records, args.seed * 1000 + conv)
        picks = rng.sample(range(conv_records), args.turns)
        messages = []
        for turn, index in enumerate(picks):
            prompt = f'{text}\n{question(index)}' if turn == 0 else question(index)
            messages.append(dict(role='user', content=prompt))
            choice, row = chat(args.port, dict(params, seed=args.seed + 100 * conv + turn), messages)
            answer = choice['message']['content'] or ''
            messages.append(dict(role='assistant', content=answer))
            rows.append(dict(kind='turn', conv=conv, turn=turn, correct=row['finish'] == 'stop' and
                             answer.strip() == str(codes[index]), **row))
            if turn + 1 < args.turns:
                for cold in range(args.cold):
                    cold_text, cold_codes = ledger(cold_records, rng.randrange(1 << 30))
                    target = rng.randrange(cold_records)
                    msg = [dict(role='user', content=f'{cold_text}\n{question(target)}')]
                    choice, row = chat(args.port, dict(params, seed=rng.randrange(1 << 30)), msg, secrets.token_hex(8))
                    if row['cache_n']:
                        raise ValueError('salted cold request hit the prefix cache')
                    rows.append(dict(kind='cold', conv=conv, turn=turn, correct=row['finish'] == 'stop' and
                                     (choice['message']['content'] or '').strip() == str(cold_codes[target]), **row))
    later = [r for r in rows if r['kind'] == 'turn' and r['turn'] > 0]
    total = sum(r['cache_n'] + r['prompt_n'] for r in later)
    summary = dict(
        later_turns=len(later), reused_tokens=sum(r['cache_n'] for r in later), total_prompt_tokens=total,
        reuse=sum(r['cache_n'] for r in later) / total, processed_tokens=sum(r['prompt_n'] for r in later),
        prompt_ms_median=statistics.median(r['prompt_ms'] for r in later),
        wall_s_median=statistics.median(r['wall_s'] for r in later),
        turns_correct=sum(r['correct'] for r in rows if r['kind'] == 'turn'),
        turns=sum(r['kind'] == 'turn' for r in rows),
        cold_correct=sum(r['correct'] for r in rows if r['kind'] == 'cold'), cold=sum(r['kind'] == 'cold' for r in rows))
    return dict(args={k: v for k, v in vars(args).items() if k != 'receipt'}, ledger_records=conv_records,
                cold_records=cold_records, params=params, summary=summary, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--conversations', type=int, default=6)
    parser.add_argument('--turns', type=int, default=3)
    parser.add_argument('--ledger-tokens', type=int, default=8192)
    parser.add_argument('--cold', type=int, default=8, help='unrelated requests between turns')
    parser.add_argument('--cold-tokens', type=int, default=8192)
    parser.add_argument('--seed', type=int, default=61)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    if args.turns < 2 or args.conversations < 1 or args.cold < 0:
        parser.error('need at least two turns, one conversation and a nonnegative --cold')
    result = run(args)
    with args.receipt.open('x') as sink:
        json.dump(result, sink, indent=2)
    print(json.dumps(result['summary']))


if __name__ == '__main__':
    main()
