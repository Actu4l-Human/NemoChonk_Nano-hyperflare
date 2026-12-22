"""Select source chunks for a single question without indexing the whole vocabulary."""
from collections import Counter
from collections.abc import Iterator
from heapq import nlargest
from math import fsum
import re


_TOKEN = re.compile(r'(?<!\w)[+-]?\d+(?:\.\d+)?\b|\w+')
_BREAK = re.compile(r'\r\n?|\n')


def _spans(document: str, chunk_lines: int) -> Iterator[tuple[int, int]]:
    start = 0
    for line, match in enumerate(_BREAK.finditer(document), 1):
        if line % chunk_lines == 0:
            yield start, match.end()
            start = match.end()
    if start < len(document):
        yield start, len(document)


def retrieve(document: str, query: str, *, chunk_lines: int = 64, top_k: int = 4) -> str:
    """Return matching chunks in source order, preserving their original line endings.

    Each distinct query token contributes the reciprocal of its chunk frequency.
    Equal scores favor earlier chunks. No token overlap yields an empty string.
    """
    if chunk_lines < 1 or top_k < 0:
        raise ValueError('chunk_lines must be positive and top_k nonnegative')
    if not top_k or not document:
        return ''
    terms = {m[0].casefold() for m in _TOKEN.finditer(query)}
    if not terms:
        return ''

    frequency = Counter()
    candidates = []
    for start, end in _spans(document, chunk_lines):
        hits = terms.intersection(m[0].casefold() for m in _TOKEN.finditer(document, start, end))
        if hits:
            frequency.update(hits)
            candidates.append((start, end, hits))

    if len(candidates) > top_k:
        candidates = nlargest(top_k, candidates, key=lambda chunk: fsum(1 / frequency[t] for t in chunk[2]))
        candidates.sort()
    return ''.join(document[start:end] for start, end, _ in candidates)
