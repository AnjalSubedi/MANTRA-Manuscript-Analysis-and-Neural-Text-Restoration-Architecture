"""Devanagari akshara segmentation, disputed-span extraction, and edit structure classification."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

from stage2_htr.orthography import orthographic_tag


_ATTACH_AFTER_BASE = frozenset(
    {"MATRA_UPPER", "MATRA_LOWER", "MATRA_SIDE", "NASAL_MOD", "VIRAMA_JOIN"}
)
_VIRAMA = "\u094d"
_NUKTA = "\u093c"
_JOINERS = frozenset({"\u200c", "\u200d"})


@dataclass
class DisputedSpan:
    """One non-overlapping uncertain Devanagari akshara span across competing transcriptions."""

    span_id: int
    akshara_start: int
    akshara_end: int
    char_start: int
    char_end: int
    raw_text: str
    candidates: list[str]
    candidate_support: dict[str, int]
    is_gap: bool


def akshara_char_spans(text: str) -> list[tuple[int, int]]:
    """Return exact half-open [start, end) character index ranges for each Devanagari akshara."""
    n = len(text)
    spans: list[tuple[int, int]] = []
    i = 0
    while i < n:
        tag = orthographic_tag(text[i])
        if tag == "CONSONANT":
            start = i
            i += 1
            while True:
                while i < n and text[i] == _NUKTA:
                    i += 1
                j = i
                if j < n and text[j] == _VIRAMA:
                    j += 1
                    while j < n and text[j] in _JOINERS:
                        j += 1
                    if j < n and orthographic_tag(text[j]) == "CONSONANT":
                        i = j + 1
                        continue
                break
            while i < n and orthographic_tag(text[i]) in _ATTACH_AFTER_BASE:
                i += 1
            spans.append((start, i))
        elif tag == "VOWEL_INDEP":
            start = i
            i += 1
            while i < n and orthographic_tag(text[i]) in _ATTACH_AFTER_BASE:
                i += 1
            spans.append((start, i))
        else:
            spans.append((i, i + 1))
            i += 1
    return spans


def segment_aksharas(text: str) -> list[str]:
    """Split a Devanagari string into losslessly joinable orthographic units (aksharas)."""
    return [text[s:e] for s, e in akshara_char_spans(text)]


def classify_edit_structure(raw_span: str, cand_span: str) -> str:
    """Categorize a span edit by the Devanagari structural roles of modified characters."""
    if raw_span == cand_span:
        return "NO_CHANGE"
    sm = SequenceMatcher(None, raw_span, cand_span, autojunk=False)
    changed_tags: set[str] = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        for ch in raw_span[i1:i2]:
            changed_tags.add(orthographic_tag(ch))
        for ch in cand_span[j1:j2]:
            changed_tags.add(orthographic_tag(ch))
    non_space = changed_tags - {"SPACE"}
    if not non_space:
        return "SPACE"
    if non_space <= {"MATRA_UPPER", "MATRA_LOWER", "MATRA_SIDE"}:
        return "MATRA"
    if non_space <= {"NASAL_MOD"}:
        return "NASAL_MOD"
    if non_space <= {"DIGIT", "PUNCT_MARK"}:
        return "PUNCT_DIGIT"
    if "VIRAMA_JOIN" in non_space and not (
        non_space & {"MATRA_UPPER", "MATRA_LOWER", "MATRA_SIDE", "NASAL_MOD", "DIGIT", "PUNCT_MARK"}
    ):
        return "VIRAMA_CONJUNCT"
    if non_space <= {"CONSONANT", "VOWEL_INDEP"}:
        return "BASE_CHAR"
    return "MIXED"


def apply_span_edit(line: str, char_start: int, char_end: int, replacement: str) -> str:
    """Apply one bounded replacement inside `line` while keeping outside context identical."""
    if not (0 <= char_start <= char_end <= len(line)):
        raise ValueError(f"Invalid span [{char_start}, {char_end}) for line length {len(line)}")
    edited = line[:char_start] + replacement + line[char_end:]
    assert edited[:char_start] == line[:char_start]
    if char_end < len(line):
        tail_len = len(line) - char_end
        assert edited[-tail_len:] == line[char_end:]
    return edited


def _align_akshara_opcodes(src: list[str], dst: list[str]) -> list[tuple[str, int, int, int, int]]:
    """Compute exact minimum-cost Levenshtein opcodes between akshara lists."""
    m, n = len(src), len(dst)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i
    for j in range(1, n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        si = src[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, n + 1):
            cost = 0 if si == dst[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)

    ops: list[tuple[str, int, int, int, int]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and src[i - 1] == dst[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("equal", i - 1, i, j - 1, j))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("replace", i - 1, i, j - 1, j))
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ops.append(("insert", i, i, j - 1, j))
            j -= 1
        else:
            ops.append(("delete", i - 1, i, j, j))
            i -= 1
    ops.reverse()

    merged: list[tuple[str, int, int, int, int]] = []
    for op, a0, a1, b0, b1 in ops:
        if op == "equal":
            if merged and merged[-1][0] == "equal":
                _, pa0, _, pb0, _ = merged[-1]
                merged[-1] = ("equal", pa0, a1, pb0, b1)
            else:
                merged.append((op, a0, a1, b0, b1))
        else:
            if merged and merged[-1][0] != "equal":
                _, pa0, _, pb0, _ = merged[-1]
                merged[-1] = ("edit", pa0, a1, pb0, b1)
            else:
                merged.append(("edit", a0, a1, b0, b1))
    return merged


def _project_interval(opcodes: list[tuple[str, int, int, int, int]], dst: list[str], a_start: int, a_end: int) -> str:
    """Extract the substring in `dst` aligned to `[a_start, a_end)` in `src`."""
    # Map each boundary k in [0..len(src)] to earliest/latest position in dst.
    # For a contiguous query [a_start, a_end), find aligned dst pieces overlapping [a_start, a_end).
    pieces: list[str] = []
    for kind, s0, s1, d0, d1 in opcodes:
        if s0 == s1:
            # Insertion gap in src: include only when querying this exact gap or strictly inside [a_start, a_end)
            if (a_start == a_end == s0) or (a_start < s0 < a_end):
                pieces.append("".join(dst[d0:d1]))
            continue
        # Non-empty src interval [s0, s1)
        if s1 <= a_start or s0 >= a_end:
            continue
        if kind == "equal":
            left = max(a_start, s0) - s0
            right = min(a_end, s1) - s0
            pieces.append("".join(dst[d0 + left : d0 + right]))
        else:
            pieces.append("".join(dst[d0:d1]))
    return "".join(pieces)


def extract_disputed_spans(top1: str, alternatives: list[str]) -> list[DisputedSpan]:
    """Identify minimal non-overlapping disputed akshara spans between `top1` and alternatives."""
    top_char_spans = akshara_char_spans(top1)
    top_units = [top1[s:e] for s, e in top_char_spans]
    alt_alignments: list[tuple[list[str], list[tuple[str, int, int, int, int]]]] = []
    raw_intervals: list[tuple[int, int]] = []

    for alt in alternatives:
        if alt == top1:
            alt_alignments.append((top_units, [("equal", 0, len(top_units), 0, len(top_units))]))
            continue
        dst_units = segment_aksharas(alt)
        opcodes = _align_akshara_opcodes(top_units, dst_units)
        alt_alignments.append((dst_units, opcodes))
        for kind, s0, s1, _, _ in opcodes:
            if kind != "equal":
                raw_intervals.append((s0, s1))

    if not raw_intervals:
        return []

    raw_intervals.sort(key=lambda iv: (iv[0], iv[1]))
    merged: list[tuple[int, int]] = []
    for s0, s1 in raw_intervals:
        if not merged:
            merged.append((s0, s1))
            continue
        p0, p1 = merged[-1]
        same_gap = (p0 == p1 == s0 == s1)
        overlap = (s0 < p1) and (p0 < s1 or p0 == p1 == s0)
        gap_inside = (s0 == s1 and p0 < s0 < p1) or (p0 == p1 and s0 < p0 < s1)
        if same_gap or overlap or gap_inside:
            merged[-1] = (min(p0, s0), max(p1, s1))
        else:
            merged.append((s0, s1))

    spans: list[DisputedSpan] = []
    for span_id, (a0, a1) in enumerate(merged):
        is_gap = a0 == a1
        if is_gap:
            c_pos = top_char_spans[a0][0] if a0 < len(top_char_spans) else len(top1)
            c0, c1 = c_pos, c_pos
        else:
            c0 = top_char_spans[a0][0]
            c1 = top_char_spans[a1 - 1][1]
        raw_text = top1[c0:c1]

        support: Counter[str] = Counter()
        ordered_cands: list[str] = [raw_text]
        seen = {raw_text}
        for dst_units, opcodes in alt_alignments:
            proj = _project_interval(opcodes, dst_units, a0, a1)
            support[proj] += 1
            if proj not in seen:
                seen.add(proj)
                ordered_cands.append(proj)

        spans.append(
            DisputedSpan(
                span_id=span_id,
                akshara_start=a0,
                akshara_end=a1,
                char_start=c0,
                char_end=c1,
                raw_text=raw_text,
                candidates=ordered_cands,
                candidate_support=dict(support),
                is_gap=is_gap,
            )
        )
    return spans
