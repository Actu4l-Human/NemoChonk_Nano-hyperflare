#!/usr/bin/env python3
"""Measure serial native Flare chat requests. Only the label and synthetic metadata are saved."""
import argparse
from contextlib import closing, nullcontext
from http.client import HTTPConnection, HTTPException
import json
import math
from pathlib import Path
import random
import secrets
from statistics import median
import sys
import time

# The launcher serves the pinned checkpoint under the last part of its repository name.
MODEL = json.loads((Path(__file__).resolve().parents[2] / 'model/checkpoint.json').read_text())['repository'].split('/')[-1]
PARAMS = dict(model=MODEL, stream=False, temperature=1.0, top_p=1.0, min_p=0.005, max_tokens=8192)


def task(case):
    if case == "retrieval":
        codes = random.Random(41).sample(range(10000000, 100000000), 384)
        records = "\n".join(f"Locker {i:03d}: {code}" for i, code in enumerate(codes))
        return f"{records}\nReturn only the eight-digit code for locker 217.", str(codes[217])
    if case == "code":
        return ('''What does this Python 3.12 program print? Return only the JSON array.
import json
cache = {}
misses = []
for key in "abacbadcb":
    if key in cache:
        del cache[key]
    else:
        misses.append(key)
        if len(cache) == 3:
            del cache[next(iter(cache))]
    cache[key] = True
print(json.dumps(["".join(misses), "".join(cache)]))''', ["abcdcb", "dcb"])
    if case == "json":
        return ("Scores: Mira 15, Jo 8, Kai 29, Zoe 12. Return only a JSON array of names "
                "in descending score order, excluding scores below 10.", ["Kai", "Mira", "Zoe"])
    return "Compute (437 * 83) - (126 * 17). Reply with only the integer, no separators.", str(437 * 83 - 126 * 17)


def correct(text, expected):
    if not isinstance(text, str):
        return False
    if isinstance(expected, list):
        try:
            return json.loads(text) == expected
        except (ValueError, RecursionError):
            return False
    return text.strip() == expected


def count(obj, key):
    n = obj[key]
    if type(n) is not int or n < 0:
        raise ValueError(key)
    return n


def positive(x):
    if type(x) not in (float, int) or not math.isfinite(x) or x <= 0:
        raise ValueError("invalid timing")
    return x


def nonnegative(x):
    if type(x) not in (float, int) or not math.isfinite(x) or x < 0:
        raise ValueError("invalid timing")
    return x


def metrics(reply):
    t = reply["timings"]
    row = {k: count(t, k) for k in ("cache_n", "prompt_n", "predicted_n")}
    row["prompt_ms"] = positive(t["prompt_ms"])
    row["predicted_ms"] = nonnegative(t["predicted_ms"])
    # Native prompt_n excludes cache hits. First-to-last decode spans n - 1 intervals;
    # single-step completions emit all tokens in one batch so predicted_ms == 0.
    prompt = row["cache_n"] + row["prompt_n"]
    generated = row["predicted_n"]
    if not generated:
        raise ValueError("empty completion")
    has_intervals = row["predicted_ms"] > 0 and generated > 1
    rate = positive((generated - 1) * 1000 / row["predicted_ms"]) if has_intervals else 0.0
    reported = nonnegative(t.get("predicted_per_second", rate))
    if not prompt or not math.isclose(reported, rate, rel_tol=0.001, abs_tol=1e-9):
        raise ValueError("inconsistent timings")
    row["prompt_tokens"] = prompt
    if has_intervals:
        row["decode_tps"] = rate
    if "draft_n" in t or "draft_n_accepted" in t:
        row.update(draft_n=count(t, "draft_n"), draft_n_accepted=count(t, "draft_n_accepted"))
        if not row["draft_n"] or row["draft_n_accepted"] > row["draft_n"]:
            raise ValueError("impossible draft count")
    usage = reply["usage"]
    for key, value in (("prompt_tokens", prompt), ("completion_tokens", generated)):
        if count(usage, key) != value:
            raise ValueError("usage mismatch")
    prompt_details = usage.get("prompt_tokens_details") or {}
    if "cached_tokens" in prompt_details and count(prompt_details, "cached_tokens") != row["cache_n"]:
        raise ValueError("cache usage mismatch")
    details = usage.get("completion_tokens_details") or {}
    if "reasoning_tokens" in details:
        row["reasoning_tokens"] = count(details, "reasoning_tokens")
        if row["reasoning_tokens"] > generated:
            raise ValueError("impossible reasoning count")
    return row


def request(port, body, expected):
    row = {"errors": []}
    start = time.perf_counter()
    try:
        with closing(HTTPConnection("127.0.0.1", port, timeout=1200)) as conn:
            conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                row["status"] = response.status
                if response.status != 200:
                    row["errors"].append("http")
                    return row
                data = response.read()
    except (OSError, HTTPException):
        row["errors"].append("transport")
        return row
    finally:
        row["wall_ms"] = (time.perf_counter() - start) * 1000
    try:
        reply = json.loads(data)
        choice, = reply["choices"]
        if reply.get("model") != MODEL:
            row["errors"].append("wrong_model")
        finish = choice["finish_reason"]
        if finish != "stop":
            row["errors"].append("truncated" if finish == "length" else "unexpected_finish")
        if not correct(choice["message"].get("content"), expected):
            row["errors"].append("wrong_answer")
    except (KeyError, TypeError, AttributeError, ValueError, RecursionError):
        row["errors"].append("invalid_response")
        return row
    try:
        row.update(metrics(reply))
    except (KeyError, TypeError, AttributeError, ValueError, OverflowError):
        row["errors"].append("invalid_timings_or_usage")
    return row


def benchmark(args):
    prompt, expected = task(args.case)
    params = dict(PARAMS, reasoning_effort=args.effort)
    shared = secrets.token_hex(8) if args.repeat_prefix else None
    rows = []
    for i in range(-args.warmup, args.runs):
        salt = shared or secrets.token_hex(8)
        message = {"role": "user", "content": prompt}
        seed = (42 + i) % 2**32
        body = json.dumps(dict(params, seed=seed, cache_salt=salt, messages=[message])).encode()
        row = request(args.port, body, expected)
        if not row["errors"] and not shared and row["cache_n"]:
            row["errors"].append("unexpected_cache_hit")
        if not row["errors"] and shared and i >= 0 and not row["cache_n"]:
            row["errors"].append("cache_miss")
        row.update(warmup=i < 0, seed=seed)
        rows.append(row)
        print(f"{i}: {row['errors'] or 'ok'} ({row['wall_ms']:.1f} ms)", file=sys.stderr)
        if "transport" in row["errors"] or "http" in row["errors"]:
            break
    measured = [r for r in rows if not r["warmup"]]
    valid = [r for r in measured if not r["errors"]]
    summary = {}
    for key in ("wall_ms", "prompt_tokens", "cache_n", "prompt_n", "prompt_ms", "predicted_n",
                "predicted_ms", "decode_tps", "reasoning_tokens", "draft_n", "draft_n_accepted"):
        values = [r[key] for r in valid if key in r]
        if values:
            summary[key] = dict(n=len(values), median=median(values), min=min(values), max=max(values))
    offered = sum(r.get("draft_n", 0) for r in valid)
    if offered:
        summary["draft_acceptance"] = sum(r.get("draft_n_accepted", 0) for r in valid) / offered
    return dict(valid=len(valid) == args.runs and not any(r["errors"] for r in rows),
                label=args.label, port=args.port, case=args.case, params=params, repeat_prefix=args.repeat_prefix,
                runs=args.runs, warmup=args.warmup, samples=rows, passed=len(valid), failed=len(measured)-len(valid),
                warmup_failed=sum(bool(r["errors"]) for r in rows if r["warmup"]), summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8888)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--effort", choices=("none", "low", "high", "max"), default="low")
    parser.add_argument("--case", choices=("arithmetic", "retrieval", "json", "code"), default="arithmetic")
    parser.add_argument("--repeat-prefix", action="store_true", help="Reuse one prompt including warmups")
    parser.add_argument("--receipt", type=Path, metavar="PATH", help="Write a new JSON file")
    parser.add_argument("--label", default="", help="Saved verbatim; do not include secrets")
    args = parser.parse_args()
    if args.repeat_prefix and not args.warmup:
        parser.error("--repeat-prefix requires at least one warmup")
    if not 1 <= args.port <= 65535 or args.runs < 1 or args.warmup < 0:
        parser.error("port must be 1..65535, runs positive and warmup nonnegative")
    try:
        with args.receipt.open("x", encoding="utf-8") if args.receipt else nullcontext() as output:
            report = benchmark(args)
            text = json.dumps(report, indent=2, allow_nan=False)
            if output is not None:
                print(text, file=output)
            print(text)
    except OSError as exc:
        parser.error(f"output failed: {exc.strerror}")
    return int(not report["valid"])


if __name__ == "__main__":
    raise SystemExit(main())
