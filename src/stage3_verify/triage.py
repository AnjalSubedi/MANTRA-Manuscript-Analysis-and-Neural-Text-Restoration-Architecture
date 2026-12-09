"""Line and span uncertainty metrics and review-budget error-capture triage."""

from __future__ import annotations

from collections.abc import Sequence
import torch

from stage2_htr.metrics import edit_distance
from stage3_verify.ctc_scorer import BeamCandidate


def _norm_edit_dist(a: str, b: str) -> float:
    denom = max(1, len(a), len(b))
    return edit_distance(a, b) / denom


def compute_line_uncertainty(
    nbest: Sequence[BeamCandidate],
    *,
    seed_predictions: Sequence[str] | None = None,
    log_probs_1d: torch.Tensor | None = None,
    length: int | None = None,
) -> dict[str, float | int]:
    """Compute acoustic, beam-margin, and cross-seed disagreement uncertainty scores."""
    if not nbest:
        raise ValueError("nbest must contain at least one BeamCandidate")
    top1_text = nbest[0].text
    line_len = len(top1_text)

    beam_margin = (nbest[0].total_score - nbest[1].total_score) if len(nbest) >= 2 else 50.0
    norm_beam_margin = beam_margin / max(1, line_len)
    beam_disagreement = (
        sum(_norm_edit_dist(top1_text, cand.text) for cand in nbest[1:]) / (len(nbest) - 1)
        if len(nbest) >= 2
        else 0.0
    )

    seed_disagreement = 0.0
    if seed_predictions and len(seed_predictions) >= 2:
        pairs = []
        n_s = len(seed_predictions)
        for i in range(n_s):
            for j in range(i + 1, n_s):
                pairs.append(_norm_edit_dist(seed_predictions[i], seed_predictions[j]))
        seed_disagreement = sum(pairs) / len(pairs)

    nonblank_entropy = 0.0
    if log_probs_1d is not None:
        lp = log_probs_1d[:, 0, :] if log_probs_1d.ndim == 3 else log_probs_1d
        end = lp.shape[0] if length is None else int(length)
        lp_sub = lp[:end].detach().to(device="cpu", dtype=torch.float32)
        probs = lp_sub.exp()
        mask = probs[:, 0] < 0.90
        if mask.any():
            masked_probs = probs[mask]
            masked_lp = lp_sub[mask]
            frame_ent = -(torch.where(masked_lp > -30.0, masked_probs * masked_lp, 0.0)).sum(dim=-1)
            nonblank_entropy = float(frame_ent.mean().item())

    return {
        "beam_margin": float(beam_margin),
        "norm_beam_margin": float(norm_beam_margin),
        "neg_norm_beam_margin": float(-norm_beam_margin),
        "beam_disagreement": float(beam_disagreement),
        "seed_disagreement": float(seed_disagreement),
        "nonblank_entropy": float(nonblank_entropy),
        "line_length": int(line_len),
    }


def error_capture_curve(
    records: Sequence[dict],
    score_key: str,
    *,
    higher_is_more_uncertain: bool = True,
    budgets: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5),
) -> list[dict]:
    """Rank lines by `score_key` and report how many ground-truth edits are captured per review budget."""
    if not records:
        raise ValueError("records must be nonempty")
    ordered = sorted(
        enumerate(records),
        key=lambda item: (-float(item[1][score_key]) if higher_is_more_uncertain else float(item[1][score_key]), item[0]),
    )
    ranked_rows = [item[1] for item in ordered]
    total_edits = sum(int(r["edits"]) for r in ranked_rows)
    n_lines = len(ranked_rows)

    curve: list[dict] = []
    for budget in budgets:
        k = max(1, min(n_lines, round(budget * n_lines)))
        reviewed = ranked_rows[:k]
        edits_cap = sum(int(r["edits"]) for r in reviewed)
        chars_cap = sum(int(r["ref_chars"]) for r in reviewed)
        curve.append({
            "budget": float(budget),
            "lines_reviewed": int(k),
            "line_frac": k / n_lines,
            "edits_captured": int(edits_cap),
            "total_edits": int(total_edits),
            "error_capture_rate": (edits_cap / total_edits) if total_edits > 0 else 0.0,
            "mean_cer_in_reviewed": (edits_cap / chars_cap) if chars_cap > 0 else 0.0,
        })
    return curve
