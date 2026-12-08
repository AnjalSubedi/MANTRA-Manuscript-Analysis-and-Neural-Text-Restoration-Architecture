"""Devanagari orthographic auxiliary supervision and diplomatic mark-error analytics.

Maps diplomatic Old Nepali Unicode code points into 10 structural orthographic classes
(plus CTC blank = 0) so an auxiliary CTC head can supervise vowel-sign placement,
virama/conjunct formation, nasal modifiers, digits, and punctuation during training
without changing inference decoding or runtime cost.

Also provides a matched 10-bucket generic auxiliary control (non-linguistic hash buckets)
to isolate script-specific orthographic supervision from generic multi-task capacity.
"""

from __future__ import annotations

import hashlib
import unicodedata

ORTHO_CLASSES = (
    "<BLANK>",
    "VOWEL_INDEP",
    "CONSONANT",
    "MATRA_UPPER",
    "MATRA_LOWER",
    "MATRA_SIDE",
    "NASAL_MOD",
    "VIRAMA_JOIN",
    "DIGIT",
    "PUNCT_MARK",
    "SPACE",
)
ORTHO_TO_ID = {name: idx for idx, name in enumerate(ORTHO_CLASSES)}
NUM_AUX_CLASSES = len(ORTHO_CLASSES)  # 11 (blank + 10 tags)

# Explicit Devanagari code point sets (Unicode block U+0900..U+097F + formatters)
_MATRA_UPPER = {"\u0945", "\u0946", "\u0947", "\u0948", "\u0955"}  # ॅ ॆ े ै
_MATRA_LOWER = {"\u0941", "\u0942", "\u0943", "\u0944", "\u0962", "\u0963"}  # ु ू ृ ॄ
_MATRA_SIDE = {"\u093e", "\u093f", "\u0940", "\u0949", "\u094a", "\u094b", "\u094c", "\u093a", "\u093b", "\u094e", "\u094f"}  # ा ि ी ॉ ो ौ
_NASAL_MOD = {"\u0901", "\u0902", "\u0903", "\u093c"}  # ँ ं ः ़
_VIRAMA_JOIN = {"\u094d", "\u200c", "\u200d"}  # ् ZWNJ ZWJ
_VOWEL_INDEP = {chr(cp) for cp in range(0x0904, 0x0915)} | {"\u0960", "\u0961", "\u0972"}
_CONSONANTS = (
    {chr(cp) for cp in range(0x0915, 0x093A)}
    | {chr(cp) for cp in range(0x0958, 0x0960)}
    | {"\u0979", "\u097a", "\u097b", "\u097c", "\u097e", "\u097f"}
)
_DIGITS = {chr(cp) for cp in range(0x0966, 0x0970)} | set("0123456789")
_DANDAS = {"\u0964", "\u0965"}  # । ॥


def orthographic_tag(ch: str) -> str:
    """Return the Devanagari structural orthographic tag for one character."""
    if ch.isspace():
        return "SPACE"
    if ch in _VIRAMA_JOIN:
        return "VIRAMA_JOIN"
    if ch in _MATRA_UPPER:
        return "MATRA_UPPER"
    if ch in _MATRA_LOWER:
        return "MATRA_LOWER"
    if ch in _MATRA_SIDE:
        return "MATRA_SIDE"
    if ch in _NASAL_MOD:
        return "NASAL_MOD"
    if ch in _VOWEL_INDEP:
        return "VOWEL_INDEP"
    if ch in _CONSONANTS:
        return "CONSONANT"
    if ch in _DIGITS:
        return "DIGIT"
    return "PUNCT_MARK"


def generic_bucket_id(ch: str, num_buckets: int = NUM_AUX_CLASSES - 1) -> int:
    """Deterministic non-linguistic bucket in [1, num_buckets] for generic-aux ablation."""
    digest = hashlib.blake2b(ch.encode("utf-8"), digest_size=4).digest()
    return (int.from_bytes(digest, "big") % num_buckets) + 1


def encode_aux_text(text: str, mode: str) -> list[int]:
    """Encode a diplomatic string into auxiliary CTC target IDs (never emitting blank 0)."""
    if mode == "orthographic":
        return [ORTHO_TO_ID[orthographic_tag(ch)] for ch in text]
    if mode == "generic_coarse":
        return [generic_bucket_id(ch) for ch in text]
    raise ValueError(f"Unsupported aux_mode for target encoding: {mode!r}")


def normalize_sensitivity_text(text: str) -> str:
    """NFC-normalize and strip whitespace and Unicode format characters (Cf)."""
    nfc = unicodedata.normalize("NFC", text)
    return "".join(ch for ch in nfc if not ch.isspace() and unicodedata.category(ch) != "Cf")


def _align_reference_matches(prediction: str, reference: str) -> list[bool]:
    """Return whether each reference code point is matched in one optimal Levenshtein alignment."""
    m, n = len(reference), len(prediction)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        r_ch = reference[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, n + 1):
            cost = 0 if r_ch == prediction[j - 1] else 1
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + cost)

    matched = [False] * m
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference[i - 1] == prediction[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            matched[i - 1] = True
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return matched


def diplomatic_mark_stats(predictions: list[str], references: list[str]) -> dict[str, dict[str, float | int]]:
    """Measure exact reference-position retention across diplomatic Devanagari mark categories."""
    categories = ("matra_all", "matra_upper", "matra_lower", "matra_side", "virama", "nasal_mod", "danda", "digit")
    totals = {cat: 0 for cat in categories}
    retained = {cat: 0 for cat in categories}

    for pred, ref in zip(predictions, references, strict=True):
        if not ref:
            continue
        matched = _align_reference_matches(pred, ref)
        for ch, ok in zip(ref, matched, strict=True):
            hit_cats = []
            if ch in _MATRA_UPPER:
                hit_cats.extend(("matra_all", "matra_upper"))
            elif ch in _MATRA_LOWER:
                hit_cats.extend(("matra_all", "matra_lower"))
            elif ch in _MATRA_SIDE:
                hit_cats.extend(("matra_all", "matra_side"))
            elif ch == "\u094d":
                hit_cats.append("virama")
            elif ch in _NASAL_MOD:
                hit_cats.append("nasal_mod")
            elif ch in _DANDAS:
                hit_cats.append("danda")
            elif ch in _DIGITS:
                hit_cats.append("digit")
            for cat in hit_cats:
                totals[cat] += 1
                if ok:
                    retained[cat] += 1

    return {
        cat: {
            "reference_count": totals[cat],
            "retained": retained[cat],
            "retention_rate": round(retained[cat] / totals[cat], 4) if totals[cat] else None,
        }
        for cat in categories
    }
