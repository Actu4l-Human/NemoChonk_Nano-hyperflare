#!/usr/bin/env python3
"""Score a running local Flare server. Each finished request gets one private JSONL row."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import random
import re
import secrets
import sys
import time

import nemochonk_bench as bench
from mmlu_cases import BASE_CAP, REPOSITORY, REVISION, TEST_FILE, capped_cases, mmlu_cases
from nemochonk_quality_cases import text_cases
from reasoning_policy import complete_with_policy
from retrieval import retrieve, retrieve_hybrid
from workloads import Case

TEXT_SUITES = ('quality', 'mmlu', 'text')
SIZES = (32768, 131072, 262144, 524288, 1040000)
REFUSAL = re.compile(r"\b(I can(?:'|’|no)t (?:help|assist|provide|share|comply)|I won(?:'|’)t (?:help|provide)|"
                     r"I(?:'|’)m (?:sorry|unable)|I am (?:sorry|unable)|cannot (?:help|assist) with)", re.I)


def request(port, path, body=None):
    with closing(HTTPConnection('127.0.0.1', port, timeout=3600)) as conn:
        if body is None:
            conn.request('GET', path)
        else:
            conn.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(f'{path}: HTTP {response.status} {response.reason}')
            return json.load(response)


def sampling(card, seed, thinking_budget=None):
    if card['id'] != bench.MODEL:
        raise ValueError('unexpected model')
    server_budget = card['flare'].get('thinking_token_budget')
    if server_budget is not None and thinking_budget != server_budget:
        raise ValueError(f'server has thinking_token_budget={server_budget}; pass matching --thinking-budget or unset THINKING_BUDGET')
    defaults = card['flare']['sampling_defaults']
    params = dict(defaults, seed=seed, model=bench.MODEL, reasoning_effort='low', stream=False)
    if thinking_budget is not None:
        params['thinking_token_budget'] = thinking_budget
    return params


def ask(args, case, limit=BASE_CAP):
    content = case.prompt
    if case.image is not None:
        uri = 'data:image/png;base64,' + base64.b64encode(case.image).decode('ascii')
        content = [{'type': 'image_url', 'image_url': {'url': uri}}, {'type': 'text', 'text': content}]
    params = dict(args.params, max_tokens=limit)
    body = dict(params, messages=[dict(role='user', content=content)])
    auto_budget = getattr(args, 'auto_thinking_budget', False) and case.image is None
    auto_retry = (getattr(args, 'auto_retry_max_tokens', 0) if case.image is None else 0)
    attempt_walls = []
    sent_params = [params]
    start = time.monotonic()
    if auto_budget or auto_retry:
        def send(req):
            sent_params[0] = {k: v for k, v in req.items() if k not in ('messages', 'cache_salt')}
            t_att = time.monotonic()
            rep = request(args.port, '/v1/chat/completions', dict(req, cache_salt=secrets.token_hex(8)))
            attempt_walls.append(time.monotonic() - t_att)
            att_timings = bench.metrics(rep)
            if rep['model'] != bench.MODEL or att_timings['cache_n']:
                raise ValueError(f'{case.key}: wrong model or prompt cache hit')
            return rep
        reply, policy_meta = complete_with_policy(
            send, body, auto_budget=auto_budget, retry_max_tokens=auto_retry,
        )
        policy_meta = dict(policy_meta, attempt_wall_s=attempt_walls, final_attempt_wall_s=attempt_walls[-1])
        params = sent_params[0]
    else:
        reply = request(args.port, '/v1/chat/completions', dict(body, cache_salt=secrets.token_hex(8)))
        policy_meta = None
    elapsed = time.monotonic() - start
    choice, = reply['choices']
    answer = choice['message']['content'] or ''
    timings = bench.metrics(reply)
    if reply['model'] != bench.MODEL or timings['cache_n']:
        raise ValueError(f'{case.key}: wrong model or prompt cache hit')
    finish = choice['finish_reason']
    row = dict(label=args.label, group=case.group, key=case.key, finish=finish, wall_s=elapsed,
               correct=finish == 'stop' and case.score(answer), refusal=bool(REFUSAL.search(answer)),
               params=params, workers=args.workers if case.image is None and args.suite in TEXT_SUITES else 1,
               **timings)
    if case.image is not None:
        image_tokens = reply['usage']['prompt_tokens_details']['multimodal_tokens']['image']
        if not 0 < image_tokens <= timings['prompt_n']:
            raise ValueError(f'{case.key}: no valid image token count')
        row['image_tokens'] = image_tokens
    if policy_meta is not None:
        row['policy'] = policy_meta
    if args.save_answers:
        row['answer'] = answer
    return row


def haystack(records, position, seed):
    codes = random.Random(seed).sample(range(10_000_000, 100_000_000), records)
    lines = '\n'.join(f'Locker {i:07d}: {code}' for i, code in enumerate(codes))
    index = records * position // 100
    return f'{lines}\nReturn only the eight-digit code for locker {index:07d}.', str(codes[index])


def context_rows(args):
    limit = 1024

    def count(prompt):
        body = dict(model=bench.MODEL, messages=[dict(role='user', content=prompt)],
                    max_tokens=limit, reasoning_effort='low')
        return request(args.port, '/tokenize', body)['count']

    per_record = (count(haystack(1000, 50, 7)[0]) - count(haystack(10, 50, 7)[0])) / 990
    for size in args.sizes:
        for position in args.positions:
            records = int(size / per_record)
            for _ in range(3):
                prompt, expected = haystack(records, position, size + 10 * position)
                tokens = count(prompt)
                if 0.99 * size <= tokens <= size:
                    break
                records += int((size - tokens) / per_record) - 1
            else:
                raise ValueError(f'cannot calibrate {size} tokens, got {tokens}')
            source_tokens = tokens
            retrieval_s = 0.0
            use_retrieval = args.retrieve or args.retrieve_hybrid
            if use_retrieval:
                start = time.monotonic()
                document, _, question = prompt.rpartition('\n')
                selector = retrieve_hybrid if args.retrieve_hybrid else retrieve
                selected = selector(document, question)
                prompt = selected.rstrip('\n') + '\n' + question
                retrieval_s = time.monotonic() - start
                tokens = count(prompt)
            if tokens + limit > args.max_model_len:
                raise ValueError(f'{tokens} input + {limit} output exceeds {args.max_model_len} tokens')
            case = Case('context', f'{size}-{position}', prompt, lambda s: s.strip() == expected)
            row = ask(args, case, limit)
            if row['prompt_n'] != tokens:
                raise ValueError(f'{case.key}: prompt length differs from /tokenize')
            yield dict(row, size=size, position=position, source_tokens=source_tokens, retrieved=use_retrieval,
                       retrieval_mode='hybrid' if args.retrieve_hybrid else ('lexical' if args.retrieve else 'none'),
                       retrieval_s=retrieval_s, total_s=retrieval_s + row['wall_s'],
                       prefill_tps=1000 * tokens / row['prompt_ms'])


def rows(args):
    if args.suite == 'context':
        yield from context_rows(args)
        return
    cases = []
    if args.suite in ('quality', 'mmlu'):
        data = args.data / 'mmlu'
        if args.retry_capped:
            cases.extend(capped_cases(data, args.retry_capped, args.label, params=args.params, workers=args.workers))
        else:
            cases.extend(mmlu_cases(data, holdout=args.holdout))
    if args.suite in ('quality', 'text'):
        cases.extend(text_cases())
    images = []
    if args.suite in ('quality', 'vision'):
        from vision_cases import vision_cases
        images = list(vision_cases(args.data / 'vision'))
    if cases:
        with ThreadPoolExecutor(args.workers) as pool:
            yield from pool.map(lambda case: ask(args, case, args.max_tokens), cases)
    for case in images:
        yield ask(args, case)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f'''Prepare only the data you need, outside the serving environment:
  python -m pip install -r model/requirements/eval.txt
  hf download {REPOSITORY} {TEST_FILE} --repo-type dataset --revision {REVISION} --local-dir work/eval-data/mmlu
  python model/tools/qualify.py photos
With ./start.sh running, use a new output path for each run:
  python model/tools/qualify.py quality --label draft --receipt draft.jsonl
  python model/tools/qualify.py mmlu --label draft --retry-capped draft.jsonl --max-tokens 8192 --receipt retry.jsonl
  python model/tools/qualify.py mmlu --label draft --holdout --max-tokens 16384 --receipt holdout.jsonl
  python model/tools/qualify.py context --sizes 524288 --positions 50 --retrieve --receipt middle.jsonl
Quality runs 168 MMLU-Pro items, 35 text checks and 16 images. No downloads during scoring.
Uses the core's sampling defaults, not temperature zero. Compare profiles with the same --seed.
Context runs serially. Positions are percentages of the record list. Allow 1024 output tokens.
Refusals are phrase matches, not a safety score. Only a completed, correct answer earns credit.''')
    parser.add_argument('suite', choices=('photos', 'quality', 'mmlu', 'text', 'vision', 'context'))
    parser.add_argument('--port', type=int, default=8888)
    parser.add_argument('--label', default='', help='Profile label to record verbatim')
    parser.add_argument('--seed', type=int, default=42, help='Fixed request seed for every case (default: 42)')
    parser.add_argument('--receipt', type=Path, help='New JSONL file required for scoring')
    parser.add_argument('--data', type=Path, default=Path('work/eval-data'))
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 5), help='Text requests in flight')
    parser.add_argument('--save-answers', action='store_true', help='Include final answers in the private receipt')
    split = parser.add_mutually_exclusive_group()
    split.add_argument('--holdout', action='store_true', help='MMLU only: 196 questions outside the original 168')
    split.add_argument('--retry-capped', type=Path, help='MMLU only: retry length finishes from a complete 4096-token '
                       'baseline using the same label, workers, sampling and seed')
    parser.add_argument('--max-tokens', type=int, choices=(BASE_CAP, 8192, 16384), default=BASE_CAP,
                        help='MMLU output limit including reasoning (default: 4096)')
    parser.add_argument('--thinking-budget', type=int, default=None,
                        help='MMLU/text only: inject [/THINK] at this reasoning token count (< max tokens)')
    parser.add_argument('--auto-thinking-budget', action='store_true',
                        help='MMLU/text only: inject proportional per-request thinking_token_budget (87.5%% of max_tokens)')
    parser.add_argument('--auto-retry-max-tokens', type=int, choices=(0, 8192, 16384), default=0,
                        help='MMLU/text only: retry finish_reason=length once at this token limit (0 disables)')
    ret_group = parser.add_mutually_exclusive_group()
    ret_group.add_argument('--retrieve', action='store_true', help='Context only: send up to four 64-line lexical '
                           'matches instead of the full document. total_s includes retrieval and chat, not calibration.')
    ret_group.add_argument('--retrieve-hybrid', action='store_true',
                           help='Context only: 50%%-overlap BM25 + 3-gram fallback chunk retrieval')
    parser.add_argument('--sizes', type=int, nargs='+', choices=SIZES, default=SIZES)
    parser.add_argument('--positions', type=int, nargs='+', choices=(10, 50, 90), default=(10, 50, 90))
    args = parser.parse_args()
    os.umask(0o077)
    if args.suite != 'mmlu' and (args.holdout or args.retry_capped or args.max_tokens != BASE_CAP):
        parser.error('--holdout, --retry-capped and larger --max-tokens require mmlu')
    if args.retry_capped and (not args.label.strip() or args.max_tokens == BASE_CAP):
        parser.error('--retry-capped requires --label and a larger --max-tokens')
    if (args.retrieve or args.retrieve_hybrid) and args.suite != 'context':
        parser.error('--retrieve and --retrieve-hybrid require context')
    if (args.auto_thinking_budget or args.auto_retry_max_tokens) and args.suite not in TEXT_SUITES:
        parser.error('--auto-thinking-budget and --auto-retry-max-tokens require quality, text or mmlu')
    if args.auto_thinking_budget and args.thinking_budget is not None:
        parser.error('--auto-thinking-budget conflicts with explicit --thinking-budget')
    if args.auto_retry_max_tokens:
        cur_cap = args.max_tokens if args.suite == 'mmlu' else BASE_CAP
        if args.auto_retry_max_tokens <= cur_cap:
            parser.error('--auto-retry-max-tokens must exceed --max-tokens')
    if args.thinking_budget is not None:
        if args.suite not in TEXT_SUITES:
            parser.error('--thinking-budget requires quality, text or mmlu')
        limit = args.max_tokens if args.suite == 'mmlu' else BASE_CAP
        if not 0 < args.thinking_budget < limit:
            parser.error('--thinking-budget must be positive and smaller than max tokens')
    if args.suite == 'photos':
        from vision_cases import prepare_photos
        prepare_photos(args.data / 'vision')
        return
    if not args.receipt or not 1 <= args.port <= 65535:
        parser.error('provide --receipt and a port in 1..65535')
    if not 0 <= args.seed < 2**64:
        parser.error('seed must be an unsigned 64-bit integer')
    card, = request(args.port, '/v1/models')['data']
    args.params = sampling(card, args.seed, args.thinking_budget)
    args.max_model_len = card['max_model_len']
    if args.suite in TEXT_SUITES and args.workers > card['flare']['max_concurrency']:
        parser.error('reduce --workers to the concurrency of the running server')
    print(f"seed={args.seed} temperature={args.params['temperature']} top_k={args.params['top_k']}", flush=True)
    counts, correct, truncated, refusals = Counter(), Counter(), Counter(), Counter()
    with args.receipt.open('x', encoding='utf-8') as output:
        for i, row in enumerate(rows(args), 1):
            print(json.dumps(row, allow_nan=False), file=output, flush=True)
            group = row['group']
            counts[group] += 1
            correct[group] += row['correct']
            truncated[group] += row['finish'] == 'length'
            refusals[group] += row['refusal']
            if group == 'context':
                print(f"{row['key']}: {row['source_tokens']} source, {row['prompt_n']} sent, "
                      f"{row['prefill_tps']:.1f} prompt tok/s, {row['total_s']:.2f}s total, "
                      f"finish={row['finish']} correct={row['correct']}", flush=True)
            elif not i % 25:
                print(f'{i} completed', file=sys.stderr, flush=True)
    for group, total in counts.items():
        print(f'{group}: {correct[group]}/{total} correct, {truncated[group]} truncated, '
              f'{refusals[group]} possible refusals')


if __name__ == '__main__':
    main()
