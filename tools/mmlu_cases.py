"""Category-balanced MMLU-Pro subset from a pinned local parquet file."""
import hashlib
import re
from pathlib import Path

from workloads import Case

REPOSITORY = 'TIGER-Lab/MMLU-Pro'
REVISION = 'b189ec765aa7ed75c8acfea42df31fdae71f97be'
TEST_FILE = 'data/test-00000-of-00001.parquet'
TEST_SHA256 = '0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8'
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


def mmlu_cases(data_dir: Path, per_category=12):
    import duckdb
    path = Path(data_dir) / TEST_FILE
    with path.open('rb') as src:
        if hashlib.file_digest(src, 'sha256').hexdigest() != TEST_SHA256:
            raise ValueError(f'MMLU-Pro test file does not match {REVISION}')
    rows = duckdb.sql('SELECT question_id, category, question, options, answer, answer_index FROM read_parquet(?)',
                      params=[str(path)]).fetchall()
    taken = {}
    for qid, category, question, options, answer, index in sorted(
            rows, key=lambda r: hashlib.sha256(f'gb10-v1:{r[0]}'.encode()).digest()):
        if taken.get(category, 0) == per_category:
            continue
        if LETTERS[index] != answer:
            raise ValueError(f'inconsistent answer key for question {qid}')
        taken[category] = taken.get(category, 0) + 1
        choices = '\n'.join(f'{LETTERS[i]}. {option}' for i, option in enumerate(options))
        prompt = (f'The following is a multiple choice question about {category}.\n\n{question}\n\n{choices}\n\n'
                  'Think it through, then finish with a final line of the form "Answer: X" where X is the letter.')
        yield Case('mmlu', f'mmlu-{qid}', prompt, grader(answer))
