"""Category-balanced MMLU-Pro subsets from a pinned local parquet file."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from workloads import Case

REPOSITORY = 'TIGER-Lab/MMLU-Pro'
REVISION = 'b189ec765aa7ed75c8acfea42df31fdae71f97be'
TEST_FILE = 'data/test-00000-of-00001.parquet'
TEST_SHA256 = '0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8'
SUBJECTS = 14
BASE_PER_SUBJECT = 12
HOLDOUT_PER_SUBJECT = 14
BASE_CAP = 4096
LETTERS = 'ABCDEFGHIJ'
FINAL = re.compile(r'(?:the\s+)?(?:final\s+)?answer\b\s*(?:is\b)?\s*[:：]?\s*(?:\(([A-J])\)|([A-J]))[.!]?', re.I)


def grader(letter):
    def score(text):
        if not isinstance(text, str):
            return False
        last = text.rstrip().rsplit('\n', 1)[-1].replace('**', '').strip()
        match = FINAL.fullmatch(last)
        return match is not None and (match[1] or match[2]).upper() == letter
    return score


def mmlu_cases(data_dir: Path, per_category=BASE_PER_SUBJECT, *, holdout=False):
    import duckdb
    if type(per_category) is not int or per_category < 1:
        raise ValueError('per_category must be a positive integer')
    if holdout and per_category != BASE_PER_SUBJECT:
        raise ValueError('holdout requires the original per-category split')
    start = BASE_PER_SUBJECT if holdout else 0
    end = start + HOLDOUT_PER_SUBJECT if holdout else per_category
    path = Path(data_dir) / TEST_FILE
    with path.open('rb') as src:
        if hashlib.file_digest(src, 'sha256').hexdigest() != TEST_SHA256:
            raise ValueError(f'MMLU-Pro test file does not match {REVISION}')
    rows = duckdb.sql('SELECT question_id, category, question, options, answer, answer_index FROM read_parquet(?)',
                      params=[str(path)]).fetchall()
    counts = Counter(row[1] for row in rows)
    if len(counts) != SUBJECTS or min(counts.values()) < end:
        raise ValueError(f'expected {SUBJECTS} MMLU-Pro subjects with at least {end} questions each')
    rows.sort(key=lambda r: hashlib.sha256(f'gb10-v1:{r[0]}'.encode()).digest())
    seen = Counter()
    for qid, category, question, options, answer, index in rows:
        seen[category] += 1
        if not start < seen[category] <= end:
            continue
        if LETTERS[index] != answer:
            raise ValueError(f'inconsistent answer key for question {qid}')
        choices = '\n'.join(f'{LETTERS[i]}. {option}' for i, option in enumerate(options))
        prompt = (f'The following is a multiple choice question about {category}.\n\n{question}\n\n{choices}\n\n'
                  'Think it through, then finish with a final line of the form "Answer: X" where X is the letter.')
        yield Case('mmlu', f'mmlu-{qid}', prompt, grader(answer))


def capped_cases(data_dir: Path, receipt: Path, label: str, *, params, workers):
    """Retry only length finishes from a complete baseline with the same sampler and seed."""
    if not label.strip():
        raise ValueError('a baseline profile label is required')
    cases = {case.key: case for case in mmlu_cases(data_dir)}
    expected = dict(params, max_tokens=BASE_CAP)
    capped = {}
    with receipt.open(encoding='utf-8') as src:
        for line_no, line in enumerate(src, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or not isinstance(row.get('group'), str):
                raise ValueError(f'invalid receipt row {line_no}')
            if row['group'] != 'mmlu':
                continue
            key = row.get('key')
            if row.get('label') != label or row.get('workers') != workers:
                raise ValueError(f'unexpected MMLU profile or worker count at row {line_no}')
            if not isinstance(key, str) or key not in cases or key in capped:
                raise ValueError(f'unknown or duplicate MMLU key at row {line_no}')
            if row.get('params') != expected or type(row['params'].get('seed')) is not int:
                raise ValueError(f'{key}: expected matching sampling and a {BASE_CAP}-token baseline')
            finish, tokens = row.get('finish'), row.get('predicted_n')
            if finish not in ('stop', 'length') or type(tokens) is not int or not 0 < tokens <= BASE_CAP:
                raise ValueError(f'{key}: invalid finish or token count')
            if finish == 'length' and (tokens != BASE_CAP or row.get('correct') is not False):
                raise ValueError(f'{key}: inconsistent length finish')
            capped[key] = finish == 'length'
    if len(capped) != len(cases):
        raise ValueError(f'expected all {len(cases)} original MMLU cases')
    if not any(capped.values()):
        raise ValueError('no capped MMLU cases to retry')
    return [case for key, case in cases.items() if capped[key]]
