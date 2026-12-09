"""Strictly training-only Devanagari character n-gram language model for CTC decoding."""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import pickle
from typing import Iterable


BOS_TOKEN_ID = -1


class CharNgramLM:
    """Witten-Bell smoothed character n-gram language model over integer token IDs."""

    def __init__(self, order: int, vocab_size: int):
        if order < 1:
            raise ValueError("order must be >= 1")
        if vocab_size < 2:
            raise ValueError("vocab_size must be >= 2 (including blank)")
        self.order = int(order)
        self.vocab_size = int(vocab_size)
        self.nonblank_vocab = max(1, self.vocab_size - 1)
        self.counts: dict[tuple[int, ...], dict[int, int]] = {}
        self.totals: dict[tuple[int, ...], tuple[int, int]] = {}
        self.num_sequences = 0

    def fit(self, sequences: Iterable[list[int]]) -> "CharNgramLM":
        counts: dict[tuple[int, ...], dict[int, int]] = defaultdict(lambda: defaultdict(int))
        bos = [BOS_TOKEN_ID] * (self.order - 1)
        seq_count = 0
        for seq in sequences:
            if not seq:
                continue
            seq_count += 1
            padded = bos + seq
            for i in range(self.order - 1, len(padded)):
                tok = padded[i]
                counts[()][tok] += 1
                for k in range(1, self.order):
                    ctx = tuple(padded[i - k : i])
                    counts[ctx][tok] += 1
        self.counts = {ctx: dict(table) for ctx, table in counts.items()}
        self.totals = {ctx: (sum(table.values()), len(table)) for ctx, table in self.counts.items()}
        self.num_sequences = seq_count
        return self

    def prob(self, context: tuple[int, ...], token_id: int) -> float:
        """Compute smoothed conditional probability P(token_id | context)."""
        ctx = context[-(self.order - 1) :] if self.order > 1 else ()
        uni_total, _ = self.totals.get((), (0, 0))
        uni_count = self.counts.get((), {}).get(token_id, 0)
        p = (uni_count + 0.5) / (uni_total + 0.5 * self.nonblank_vocab)
        # Iteratively interpolate upward from 1-gram up to full context order.
        for k in range(1, len(ctx) + 1):
            sub_ctx = ctx[-k:]
            tot = self.totals.get(sub_ctx)
            if tot is None or tot[0] == 0:
                continue
            n_total, t_unique = tot
            c = self.counts[sub_ctx].get(token_id, 0)
            denom = n_total + t_unique
            p = (c / denom) + (t_unique / denom) * p
        return p


class InterpolatedCharLM:
    """Domain-interpolated character LM combining real manuscript and space-stripped synthetic models."""

    def __init__(
        self,
        real_lm: CharNgramLM,
        synth_lm: CharNgramLM | None,
        char_to_id: dict[str, int],
        *,
        real_weight: float = 0.5,
        metadata: dict | None = None,
    ):
        if not 0.0 <= real_weight <= 1.0:
            raise ValueError("real_weight must lie in [0.0, 1.0]")
        self.real_lm = real_lm
        self.synth_lm = synth_lm
        self.char_to_id = dict(char_to_id)
        self.real_weight = float(real_weight)
        self.space_id = self.char_to_id.get(" ")
        self.order = max(real_lm.order, synth_lm.order if synth_lm is not None else 1)
        self.metadata = dict(metadata or {})
        self._cache: dict[tuple[tuple[int, ...], tuple[int, ...] | None, int], float] = {}

    def set_real_weight(self, real_weight: float) -> None:
        if not 0.0 <= real_weight <= 1.0:
            raise ValueError("real_weight must lie in [0.0, 1.0]")
        if self.real_weight != float(real_weight):
            self.real_weight = float(real_weight)
            self._cache.clear()

    def log_prob(self, prefix: tuple[int, ...], token_id: int) -> float:
        """Return natural log probability of appending `token_id` after `prefix`."""
        real_k = self.real_lm.order - 1
        ctx_real = prefix[-real_k:] if real_k > 0 else ()
        if self.synth_lm is None or token_id == self.space_id:
            ctx_synth = None
        else:
            synth_k = self.synth_lm.order - 1
            if synth_k <= 0:
                ctx_synth = ()
            elif self.space_id is None:
                ctx_synth = prefix[-synth_k:]
            else:
                ctx_synth = tuple(tok for tok in prefix if tok != self.space_id)[-synth_k:]

        key = (ctx_real, ctx_synth, token_id)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        p_real = self.real_lm.prob(ctx_real, token_id)
        if ctx_synth is None:
            p = p_real
        else:
            p_synth = self.synth_lm.prob(ctx_synth, token_id)
            p = self.real_weight * p_real + (1.0 - self.real_weight) * p_synth
        lp = math.log(max(p, 1e-12))
        self._cache[key] = lp
        return lp

    def save(self, path: Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "real_lm": self.real_lm,
            "synth_lm": self.synth_lm,
            "char_to_id": self.char_to_id,
            "real_weight": self.real_weight,
            "metadata": self.metadata,
        }
        with out.open("wb") as stream:
            pickle.dump(payload, stream)
        return out

    @classmethod
    def load(cls, path: Path) -> "InterpolatedCharLM":
        with Path(path).open("rb") as stream:
            payload = pickle.load(stream)
        return cls(
            real_lm=payload["real_lm"],
            synth_lm=payload.get("synth_lm"),
            char_to_id=payload["char_to_id"],
            real_weight=payload.get("real_weight", 0.5),
            metadata=payload.get("metadata", {}),
        )


def _check_train_manifest_path(path: Path) -> None:
    stem = path.stem.lower()
    if any(forbidden in stem for forbidden in ("val", "test")):
        raise ValueError(
            f"Refusing to build train-only LM from non-train manifest: {path}"
        )


def _read_encoded_lines(
    manifest_csv: Path,
    char_to_id: dict[str, int],
    *,
    strip_spaces: bool = False,
) -> list[list[int]]:
    sequences: list[list[int]] = []
    with Path(manifest_csv).open("r", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            text = row.get("text", "")
            if strip_spaces:
                text = text.replace(" ", "")
            seq = [char_to_id[ch] for ch in text if ch in char_to_id and char_to_id[ch] > 0]
            if seq:
                sequences.append(seq)
    return sequences


def build_train_only_char_lm(
    real_train_csv: Path,
    synth_train_csv: Path | None,
    charset_json: Path,
    *,
    order: int = 5,
    real_weight: float = 0.5,
) -> InterpolatedCharLM:
    """Build an interpolated character n-gram LM using strictly train-split manifests."""
    real_train_csv = Path(real_train_csv)
    _check_train_manifest_path(real_train_csv)
    if synth_train_csv is not None:
        synth_train_csv = Path(synth_train_csv)
        _check_train_manifest_path(synth_train_csv)

    charset_path = Path(charset_json)
    charset = json.loads(charset_path.read_text(encoding="utf-8"))
    char_to_id = {k: int(v) for k, v in charset["char_to_id"].items()}
    vocab_size = int(charset["num_classes"])
    charset_sha = hashlib.sha256(charset_path.read_bytes()).hexdigest()

    real_seqs = _read_encoded_lines(real_train_csv, char_to_id, strip_spaces=False)
    real_lm = CharNgramLM(order=order, vocab_size=vocab_size).fit(real_seqs)

    synth_lm: CharNgramLM | None = None
    synth_lines = 0
    if synth_train_csv is not None:
        synth_seqs = _read_encoded_lines(synth_train_csv, char_to_id, strip_spaces=True)
        synth_lm = CharNgramLM(order=order, vocab_size=vocab_size).fit(synth_seqs)
        synth_lines = synth_lm.num_sequences

    metadata = {
        "order": order,
        "real_train_csv": str(real_train_csv),
        "synth_train_csv": str(synth_train_csv) if synth_train_csv is not None else None,
        "charset_sha256": charset_sha,
        "real_lines": real_lm.num_sequences,
        "synth_lines": synth_lines,
    }
    return InterpolatedCharLM(
        real_lm,
        synth_lm,
        char_to_id,
        real_weight=real_weight,
        metadata=metadata,
    )
