"""Select source chunks for single-turn questions and shared-prefix multi-turn context."""
from collections import Counter
from collections.abc import Iterator, Sequence
from heapq import nlargest
from math import fsum, gcd, log
import re


_TOKEN = re.compile(r'(?<!\w)[+-]?\d+(?:\.\d+)?\b|\w+')
_WORD = re.compile(r'\w+')
_BREAK = re.compile(r'\r\n?|\n')
_BM25_K1 = 1.2
_BM25_B = 0.75


def _validate_window_args(chunk_lines: int, stride_lines: int | None) -> int:
    if type(chunk_lines) is not int or chunk_lines < 1:
        raise ValueError('chunk_lines must be a positive integer')
    if stride_lines is None:
        return chunk_lines
    if type(stride_lines) is not int or not 1 <= stride_lines <= chunk_lines:
        raise ValueError('stride_lines must be an integer in 1..chunk_lines')
    return stride_lines


def _line_ends(document: str) -> list[int]:
    if not document:
        return []
    ends = [m.end() for m in _BREAK.finditer(document)]
    if not ends or ends[-1] < len(document):
        ends.append(len(document))
    return ends


def _spans_from_ends(ends: Sequence[int], chunk_lines: int, stride_lines: int) -> list[tuple[int, int]]:
    if not ends:
        return []
    total = len(ends)
    doc_len = ends[-1]
    spans: list[tuple[int, int]] = []
    for idx in range(0, total, stride_lines):
        start = 0 if idx == 0 else ends[idx - 1]
        end = ends[min(idx + chunk_lines, total) - 1]
        spans.append((start, end))
        if end == doc_len:
            break
    return spans


def _spans(document: str, chunk_lines: int, stride_lines: int | None = None) -> list[tuple[int, int]]:
    stride = chunk_lines if stride_lines is None else stride_lines
    return _spans_from_ends(_line_ends(document), chunk_lines, stride)


def _merge_spans(document: str, spans: Sequence[tuple[int, int]]) -> str:
    if not spans:
        return ''
    ordered = sorted(spans)
    merged: list[tuple[int, int]] = []
    cur_start, cur_end = ordered[0]
    for next_start, next_end in ordered[1:]:
        if next_start <= cur_end:
            if next_end > cur_end:
                cur_end = next_end
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = next_start, next_end
    merged.append((cur_start, cur_end))
    return ''.join(document[start:end] for start, end in merged)


def _iter_trigrams(text: str, start: int, end: int) -> Iterator[str]:
    for match in _WORD.finditer(text, start, end):
        raw = match[0]
        word = raw.lower().replace('_', '') if raw.isascii() else ''.join(c for c in raw.casefold() if c.isalnum())
        for idx in range(len(word) - 2):
            yield word[idx:idx + 3]


def _rank_reciprocal(
    document: str,
    ends: Sequence[int],
    spans: Sequence[tuple[int, int]],
    chunk_lines: int,
    stride_lines: int,
    terms: set[str],
    top_k: int,
    *,
    use_trigrams: bool,
) -> list[int]:
    if not terms or not top_k or not spans:
        return []
    total_lines = len(ends)
    step_lines = gcd(chunk_lines, stride_lines)
    block_hits: list[set[str]] = []
    for b_line in range(0, total_lines, step_lines):
        b_start = 0 if b_line == 0 else ends[b_line - 1]
        b_end = ends[min(b_line + step_lines, total_lines) - 1]
        stream = (
            _iter_trigrams(document, b_start, b_end)
            if use_trigrams
            else (m[0].casefold() for m in _TOKEN.finditer(document, b_start, b_end))
        )
        block_hits.append(terms.intersection(stream))

    width = chunk_lines // step_lines
    step = stride_lines // step_lines
    num_blocks = len(block_hits)
    frequency: Counter[str] = Counter()
    candidates: list[tuple[int, set[str]]] = []
    for idx in range(len(spans)):
        b0 = idx * step
        b1 = min(b0 + width, num_blocks)
        if b1 - b0 == 1:
            hits = block_hits[b0]
        else:
            hits = set()
            for sub in block_hits[b0:b1]:
                if sub:
                    hits.update(sub)
        if hits:
            frequency.update(hits)
            candidates.append((idx, hits))

    if len(candidates) <= top_k:
        return [idx for idx, _ in candidates]
    return [
        idx
        for idx, _ in nlargest(
            top_k,
            candidates,
            key=lambda item: (fsum(1 / frequency[t] for t in item[1]), -spans[item[0]][0]),
        )
    ]


def _index_bm25(
    document: str,
    ends: Sequence[int],
    spans: Sequence[tuple[int, int]],
    chunk_lines: int,
    stride_lines: int,
    vocab: set[str],
    *,
    use_trigrams: bool,
) -> tuple[int, float, Counter[str], list[tuple[int, dict[str, int], int]]]:
    total_lines = len(ends)
    step_lines = gcd(chunk_lines, stride_lines)
    block_len: list[int] = []
    block_tf: list[dict[str, int]] = []
    for b_line in range(0, total_lines, step_lines):
        b_start = 0 if b_line == 0 else ends[b_line - 1]
        b_end = ends[min(b_line + step_lines, total_lines) - 1]
        tf: dict[str, int] = {}
        count = 0
        stream = (
            _iter_trigrams(document, b_start, b_end)
            if use_trigrams
            else (m[0].casefold() for m in _TOKEN.finditer(document, b_start, b_end))
        )
        for feat in stream:
            count += 1
            if feat in vocab:
                tf[feat] = tf.get(feat, 0) + 1
        block_len.append(count)
        block_tf.append(tf)

    width = chunk_lines // step_lines
    step = stride_lines // step_lines
    num_blocks = len(block_len)
    df: Counter[str] = Counter()
    matched: list[tuple[int, dict[str, int], int]] = []
    total_len = 0
    for idx in range(len(spans)):
        b0 = idx * step
        b1 = min(b0 + width, num_blocks)
        win_len = sum(block_len[b0:b1])
        total_len += win_len
        if b1 - b0 == 1:
            tf = block_tf[b0]
        else:
            tf = {}
            for sub in block_tf[b0:b1]:
                for feat, freq in sub.items():
                    tf[feat] = tf.get(feat, 0) + freq
        if tf:
            df.update(tf.keys())
            matched.append((idx, tf, win_len))

    num_windows = len(spans)
    avg_len = (total_len / num_windows) if num_windows and total_len else 1.0
    return num_windows, avg_len, df, matched


def _rank_bm25(
    terms: set[str],
    spans: Sequence[tuple[int, int]],
    total_windows: int,
    avg_len: float,
    df: Counter[str],
    matched: Sequence[tuple[int, dict[str, int], int]],
    top_k: int,
) -> list[int]:
    if not terms or not top_k or not matched:
        return []
    idf = {
        term: log((total_windows - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
        for term in terms
        if df[term]
    }
    if not idf:
        return []

    scored: list[tuple[float, int, int]] = []
    for idx, tf, win_len in matched:
        present = [(idf[term], count) for term, count in tf.items() if term in idf]
        if not present:
            continue
        norm = _BM25_K1 * (1.0 - _BM25_B + _BM25_B * (win_len / avg_len))
        score = fsum(weight * (count * (_BM25_K1 + 1.0)) / (count + norm) for weight, count in present)
        scored.append((score, -spans[idx][0], idx))

    if len(scored) <= top_k:
        scored.sort(reverse=True)
        return [idx for _, _, idx in scored]
    return [idx for _, _, idx in nlargest(top_k, scored)]


def retrieve(
    document: str,
    query: str,
    *,
    chunk_lines: int = 64,
    top_k: int = 4,
    stride_lines: int | None = None,
    bm25: bool = False,
    trigrams: bool = False,
) -> str:
    """Return matching chunks in source order, preserving their original line endings.

    When bm25 is False, each distinct query token contributes the reciprocal of its
    chunk frequency. When bm25 is True, windows are scored with BM25 (k1=1.2, b=0.75).
    When trigrams is True and exact token matching finds no windows, falls back to
    alphanumeric character 3-grams from words of length >= 3. Equal scores favor
    earlier windows, and overlapping spans are merged without duplicating lines.
    """
    if not isinstance(document, str) or not isinstance(query, str):
        raise ValueError('document and query must be strings')
    stride = _validate_window_args(chunk_lines, stride_lines)
    if type(top_k) is not int or top_k < 0:
        raise ValueError('chunk_lines must be positive and top_k nonnegative')
    if type(bm25) is not bool or type(trigrams) is not bool:
        raise ValueError('bm25 and trigrams must be booleans')
    if not top_k or not document:
        return ''

    ends = _line_ends(document)
    spans = _spans_from_ends(ends, chunk_lines, stride)
    terms = {m[0].casefold() for m in _TOKEN.finditer(query)}
    selected: list[int] = []
    if terms:
        if bm25:
            total_w, avg_l, df, matched = _index_bm25(
                document, ends, spans, chunk_lines, stride, terms, use_trigrams=False
            )
            selected = _rank_bm25(terms, spans, total_w, avg_l, df, matched, top_k)
        else:
            selected = _rank_reciprocal(
                document, ends, spans, chunk_lines, stride, terms, top_k, use_trigrams=False
            )

    if not selected and trigrams:
        q_grams = set(_iter_trigrams(query, 0, len(query)))
        if q_grams:
            if bm25:
                total_w, avg_l, df, matched = _index_bm25(
                    document, ends, spans, chunk_lines, stride, q_grams, use_trigrams=True
                )
                selected = _rank_bm25(q_grams, spans, total_w, avg_l, df, matched, top_k)
            else:
                selected = _rank_reciprocal(
                    document, ends, spans, chunk_lines, stride, q_grams, top_k, use_trigrams=True
                )

    if not selected:
        return ''
    return _merge_spans(document, [spans[idx] for idx in selected])


def retrieve_hybrid(
    document: str,
    query: str,
    *,
    chunk_lines: int = 64,
    stride_lines: int | None = None,
    top_k: int = 4,
) -> str:
    """Retrieve overlapping windows ranked by BM25 with character 3-gram fallback."""
    if type(chunk_lines) is not int or chunk_lines < 1:
        raise ValueError('chunk_lines must be a positive integer')
    stride = (chunk_lines // 2 or 1) if stride_lines is None else stride_lines
    return retrieve(
        document,
        query,
        chunk_lines=chunk_lines,
        top_k=top_k,
        stride_lines=stride,
        bm25=True,
        trigrams=True,
    )


def stage_prefix(
    document: str,
    queries: Sequence[str] = (),
    *,
    chunk_lines: int = 64,
    stride_lines: int = 32,
    max_chunks: int = 48,
    per_query_k: int = 4,
) -> str:
    """Stage a shared multi-turn document prefix from seed queries and evenly spaced landmarks."""
    if not isinstance(document, str):
        raise ValueError('document must be a string')
    if isinstance(queries, (str, bytes, bytearray)) or not isinstance(queries, Sequence):
        raise ValueError('queries must be a sequence of strings')
    for query in queries:
        if not isinstance(query, str):
            raise ValueError('each query must be a string')
    if type(chunk_lines) is not int or chunk_lines < 1:
        raise ValueError('chunk_lines must be a positive integer')
    effective_stride = (chunk_lines // 2 or 1) if stride_lines is None else stride_lines
    stride = _validate_window_args(chunk_lines, effective_stride)
    if type(max_chunks) is not int or max_chunks < 1:
        raise ValueError('max_chunks must be an integer >= 1')
    if type(per_query_k) is not int or per_query_k < 0:
        raise ValueError('per_query_k must be an integer >= 0')
    if not document:
        return ''

    ends = _line_ends(document)
    spans = _spans_from_ends(ends, chunk_lines, stride)
    total = len(spans)
    if total <= max_chunks:
        return _merge_spans(document, spans)

    selected: set[int] = set()
    if queries and per_query_k > 0:
        query_terms = [{m[0].casefold() for m in _TOKEN.finditer(q)} for q in queries]
        token_vocab = set().union(*query_terms)
        per_query_hits: list[list[int]] = [[] for _ in queries]
        if token_vocab:
            total_w, avg_l, df, matched = _index_bm25(
                document, ends, spans, chunk_lines, stride, token_vocab, use_trigrams=False
            )
            for q_idx, terms in enumerate(query_terms):
                if terms:
                    per_query_hits[q_idx] = _rank_bm25(
                        terms, spans, total_w, avg_l, df, matched, per_query_k
                    )

        fallback_grams = {
            q_idx: grams
            for q_idx, query in enumerate(queries)
            if not per_query_hits[q_idx] and (grams := set(_iter_trigrams(query, 0, len(query))))
        }
        if fallback_grams:
            gram_vocab = set().union(*fallback_grams.values())
            total_w, avg_l, df, matched = _index_bm25(
                document, ends, spans, chunk_lines, stride, gram_vocab, use_trigrams=True
            )
            for q_idx, grams in fallback_grams.items():
                per_query_hits[q_idx] = _rank_bm25(
                    grams, spans, total_w, avg_l, df, matched, per_query_k
                )

        for hits in per_query_hits:
            if len(selected) >= max_chunks:
                break
            for idx in hits:
                if len(selected) >= max_chunks:
                    break
                selected.add(idx)

    for endpoint in (0, total - 1):
        if len(selected) < max_chunks:
            selected.add(endpoint)

    remaining = max_chunks - len(selected)
    if remaining > 0:
        pool = [idx for idx in range(total) if idx not in selected]
        if len(pool) <= remaining:
            selected.update(pool)
        else:
            pool_len = len(pool)
            for step in range(1, remaining + 1):
                selected.add(pool[round(step * (pool_len + 1) / (remaining + 1)) - 1])

    return _merge_spans(document, [spans[idx] for idx in selected])
