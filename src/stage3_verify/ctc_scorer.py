"""N-best CTC prefix beam search and exact log-space CTC visual scoring."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
import torch.nn.functional as F

from stage2_htr.ctc import _checked_input_lengths, _logaddexp
from stage2_htr.dataset import decode_ids
from stage3_verify.akshara import apply_span_edit, classify_edit_structure


@dataclass
class BeamCandidate:
    """One ranked CTC decoding hypothesis with exact acoustic and LM log-scores."""

    text: str
    token_ids: list[int]
    ctc_log_prob: float
    lm_score: float
    total_score: float


def beam_search_nbest(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    id_to_char: dict[int, str],
    *,
    n_best: int = 5,
    blank_id: int = 0,
    beam_width: int = 16,
    top_k: int = 10,
    blank_skip_prob: float = 0.995,
    lm=None,
    alpha: float = 0.0,
    beta: float = 0.0,
) -> list[list[BeamCandidate]]:
    """Return top-`n_best` ranked prefix beam hypotheses per sample."""
    if n_best < 1 or beam_width < 1 or top_k < 1:
        raise ValueError("n_best, beam_width, and top_k must be >= 1")
    lengths = _checked_input_lengths(log_probs, input_lengths, blank_id).tolist()
    lp_np = log_probs.detach().to(device="cpu", dtype=torch.float32).numpy()
    num_classes = lp_np.shape[2]
    k_cand = min(top_k + 1, num_classes)
    blank_skip_lp = math.log(blank_skip_prob) if 0.0 < blank_skip_prob < 1.0 else math.inf
    use_lm = lm is not None and alpha != 0.0

    batch_results: list[list[BeamCandidate]] = []
    for batch_idx, length in enumerate(lengths):
        beams: dict[tuple[int, ...], list[float]] = {(): [0.0, -math.inf, 0.0]}
        sample_lp = lp_np[:length, batch_idx]
        for t in range(length):
            frame = sample_lp[t]
            p_b_t = float(frame[blank_id])
            if p_b_t > blank_skip_lp:
                for vals in beams.values():
                    vals[0] = _logaddexp(vals[0], vals[1]) + p_b_t
                    vals[1] = -math.inf
                continue

            if k_cand < num_classes:
                cand_ids = np.argpartition(frame, -k_cand)[-k_cand:].tolist()
            else:
                cand_ids = list(range(num_classes))

            next_beams: dict[tuple[int, ...], list[float]] = {}
            for prefix, (pb, pnb, lm_s) in beams.items():
                total_p = _logaddexp(pb, pnb)
                entry = next_beams.get(prefix)
                if entry is None:
                    next_beams[prefix] = [total_p + p_b_t, -math.inf, lm_s]
                else:
                    entry[0] = _logaddexp(entry[0], total_p + p_b_t)

                last_tok = prefix[-1] if prefix else -1
                for c in cand_ids:
                    if c == blank_id:
                        continue
                    p_c = float(frame[c])
                    if c == last_tok:
                        if pnb > -math.inf:
                            repeat_entry = next_beams.get(prefix)
                            if repeat_entry is None:
                                next_beams[prefix] = [-math.inf, pnb + p_c, lm_s]
                            else:
                                repeat_entry[1] = _logaddexp(repeat_entry[1], pnb + p_c)
                        if pb > -math.inf:
                            new_prefix = prefix + (c,)
                            n_entry = next_beams.get(new_prefix)
                            if n_entry is None:
                                new_lm = lm_s + (alpha * lm.log_prob(prefix, c) if use_lm else 0.0) + beta
                                next_beams[new_prefix] = [-math.inf, pb + p_c, new_lm]
                            else:
                                n_entry[1] = _logaddexp(n_entry[1], pb + p_c)
                    else:
                        new_prefix = prefix + (c,)
                        n_entry = next_beams.get(new_prefix)
                        if n_entry is None:
                            new_lm = lm_s + (alpha * lm.log_prob(prefix, c) if use_lm else 0.0) + beta
                            next_beams[new_prefix] = [-math.inf, total_p + p_c, new_lm]
                        else:
                            n_entry[1] = _logaddexp(n_entry[1], total_p + p_c)

            if len(next_beams) > beam_width:
                ranked = sorted(
                    next_beams.items(),
                    key=lambda item: _logaddexp(item[1][0], item[1][1]) + item[1][2],
                    reverse=True,
                )[:beam_width]
                beams = dict(ranked)
            else:
                beams = next_beams

        top_ranked = sorted(
            beams.items(),
            key=lambda item: _logaddexp(item[1][0], item[1][1]) + item[1][2],
            reverse=True,
        )[:n_best]
        cands: list[BeamCandidate] = []
        for prefix, (pb, pnb, lm_s) in top_ranked:
            ctc_lp = _logaddexp(pb, pnb)
            toks = list(prefix)
            cands.append(
                BeamCandidate(
                    text=decode_ids(toks, id_to_char, remove_blank=False),
                    token_ids=toks,
                    ctc_log_prob=ctc_lp,
                    lm_score=lm_s,
                    total_score=ctc_lp + lm_s,
                )
            )
        batch_results.append(cands)
    return batch_results


def ctc_sequence_log_prob(
    log_probs_1d: torch.Tensor,
    length: int,
    token_ids: list[int],
    *,
    blank_id: int = 0,
) -> float:
    """Compute exact log P_CTC(token_ids | image) via the forward algorithm."""
    if log_probs_1d.ndim == 3:
        if log_probs_1d.shape[1] != 1:
            raise ValueError("log_probs_1d with 3 dims must have batch size 1")
        lp = log_probs_1d[:, 0, :]
    elif log_probs_1d.ndim == 2:
        lp = log_probs_1d
    else:
        raise ValueError("log_probs_1d must have shape [T, C] or [T, 1, C]")

    if length < 1 or length > lp.shape[0]:
        raise ValueError(f"Invalid length {length} for tensor with {lp.shape[0]} frames")
    num_classes = lp.shape[1]

    if len(token_ids) == 0:
        return float(lp[:length, blank_id].sum().item())

    if any(tok <= 0 or tok >= num_classes or tok == blank_id for tok in token_ids):
        return -math.inf

    repeats = sum(a == b for a, b in zip(token_ids, token_ids[1:]))
    if len(token_ids) + repeats > length:
        return -math.inf

    lp_f = lp[:length, None, :].to(device="cpu", dtype=torch.float32)
    targets = torch.tensor(token_ids, dtype=torch.long)
    in_len = torch.tensor([length], dtype=torch.long)
    tgt_len = torch.tensor([len(token_ids)], dtype=torch.long)
    loss = F.ctc_loss(
        lp_f, targets, in_len, tgt_len, blank=blank_id, reduction="none", zero_infinity=True
    )
    val = -float(loss.item())
    return val if math.isfinite(val) else -math.inf


def _encode_checked(text: str, char_to_id: dict[str, int]) -> list[int] | None:
    ids: list[int] = []
    for ch in text:
        tid = char_to_id.get(ch)
        if tid is None or tid <= 0:
            return None
        ids.append(int(tid))
    return ids


def _lm_sequence_score(lm, token_ids: list[int], *, alpha: float, beta: float) -> float:
    if lm is None or alpha == 0.0:
        return beta * len(token_ids)
    total = 0.0
    for i, tok in enumerate(token_ids):
        total += alpha * lm.log_prob(tuple(token_ids[:i]), tok) + beta
    return total


def score_span_candidate(
    log_probs_1d: torch.Tensor,
    length: int,
    raw_line: str,
    char_start: int,
    char_end: int,
    replacement: str,
    char_to_id: dict[str, int],
    *,
    lm=None,
    alpha: float = 0.5,
    beta: float = 0.2,
) -> dict:
    """Score inserting `replacement` at `[char_start, char_end)` against image CTC likelihood & LM."""
    cand_line = apply_span_edit(raw_line, char_start, char_end, replacement)
    raw_ids = _encode_checked(raw_line, char_to_id)
    cand_ids = _encode_checked(cand_line, char_to_id)
    raw_span = raw_line[char_start:char_end]
    edit_structure = classify_edit_structure(raw_span, replacement)
    edit_len_diff = len(replacement) - (char_end - char_start)

    if raw_ids is None or cand_ids is None:
        return {
            "representable": False,
            "cand_line": cand_line,
            "raw_ctc_lp": None,
            "cand_ctc_lp": None,
            "delta_ctc_lp": None,
            "delta_ctc_per_char": None,
            "delta_lm_lp": None,
            "edit_structure": edit_structure,
            "edit_len_diff": edit_len_diff,
        }

    raw_ctc_lp = ctc_sequence_log_prob(log_probs_1d, length, raw_ids)
    cand_ctc_lp = ctc_sequence_log_prob(log_probs_1d, length, cand_ids)
    if not (math.isfinite(raw_ctc_lp) and math.isfinite(cand_ctc_lp)):
        return {
            "representable": False,
            "cand_line": cand_line,
            "raw_ctc_lp": raw_ctc_lp,
            "cand_ctc_lp": cand_ctc_lp,
            "delta_ctc_lp": None,
            "delta_ctc_per_char": None,
            "delta_lm_lp": None,
            "edit_structure": edit_structure,
            "edit_len_diff": edit_len_diff,
        }

    delta_ctc_lp = cand_ctc_lp - raw_ctc_lp
    span_scale = max(1, len(raw_span), len(replacement))
    delta_ctc_per_char = delta_ctc_lp / span_scale
    delta_lm_lp = (
        _lm_sequence_score(lm, cand_ids, alpha=alpha, beta=beta)
        - _lm_sequence_score(lm, raw_ids, alpha=alpha, beta=beta)
    )
    return {
        "representable": True,
        "cand_line": cand_line,
        "raw_ctc_lp": raw_ctc_lp,
        "cand_ctc_lp": cand_ctc_lp,
        "delta_ctc_lp": delta_ctc_lp,
        "delta_ctc_per_char": delta_ctc_per_char,
        "delta_lm_lp": delta_lm_lp,
        "edit_structure": edit_structure,
        "edit_len_diff": edit_len_diff,
    }
