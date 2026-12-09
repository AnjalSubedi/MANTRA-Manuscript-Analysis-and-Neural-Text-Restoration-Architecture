"""Unit tests for Stage 3.1 akshara spans, CTC visual scorer, triage, and grouped verifier."""

from __future__ import annotations

from itertools import groupby, product
import math

import pytest
import torch

from stage2_htr.ctc import beam_search_decode
from stage2_htr.lm import CharNgramLM, InterpolatedCharLM
from stage3_verify.akshara import (
    apply_span_edit,
    classify_edit_structure,
    extract_disputed_spans,
    segment_aksharas,
)
from stage3_verify.ctc_scorer import beam_search_nbest, ctc_sequence_log_prob, score_span_candidate
from stage3_verify.triage import compute_line_uncertainty, error_capture_curve
from stage3_verify.verifier import grouped_cross_fit_evaluate


def test_akshara_segmentation_and_structure() -> None:
    for sample in ("श्री", "क्ष", "त्र", "ज्ञ"):
        units = segment_aksharas(sample)
        assert units == [sample]
        assert "".join(units) == sample

    sample_line = "गर्दाभया ।"
    units = segment_aksharas(sample_line)
    assert units == ["ग", "र्दा", "भ", "या", " ", "।"]
    assert "".join(units) == sample_line

    complex_line = "पुर्जीरसीपाहील्याइपक्रदायसमुद्दामानीजझगडीयाजना२संगजो"
    complex_units = segment_aksharas(complex_line)
    assert "".join(complex_units) == complex_line
    assert "र्जी" in complex_units
    assert "ल्या" in complex_units
    assert "क्र" in complex_units
    assert "द्दा" in complex_units
    assert "२" in complex_units

    assert classify_edit_structure("गर्द", "गर्दा") == "MATRA"
    assert classify_edit_structure("क", "क्") == "VIRAMA_CONJUNCT"
    assert classify_edit_structure("क", "कं") == "NASAL_MOD"
    assert classify_edit_structure("व", "ब") == "BASE_CHAR"


def test_disputed_spans_and_bounded_apply() -> None:
    top1 = "पुजीरसीपक्र"
    alts = [
        "पुर्जीरसीपक्र",      # replacement at akshara 1 ("जी" -> "र्जी")
        "पुजीरसी पक्र",       # pure zero-width gap insertion before "प"
    ]
    spans = extract_disputed_spans(top1, alts)
    assert len(spans) == 2
    gap_spans = [s for s in spans if s.is_gap]
    assert len(gap_spans) == 1
    assert gap_spans[0].raw_text == ""
    assert " " in gap_spans[0].candidates

    first = spans[0]
    assert first.raw_text == "जी"
    assert "र्जी" in first.candidates
    edited = apply_span_edit(top1, first.char_start, first.char_end, "र्जी")
    assert edited == "पुर्जीरसीपक्र"


def test_ctc_sequence_log_prob_matches_bruteforce() -> None:
    torch.manual_seed(7)
    T, C = 4, 4
    logits = torch.randn(T, C, dtype=torch.float32)
    lp = torch.log_softmax(logits, dim=-1)

    def collapse(path):
        return [tok for tok, _ in groupby(path) if tok != 0]

    for tgt in ([], [1], [1, 2], [1, 1]):
        exact_probs = []
        for path in product(range(C), repeat=T):
            if collapse(path) == tgt:
                p = sum(float(lp[t, tok].item()) for t, tok in enumerate(path))
                exact_probs.append(p)
        m = max(exact_probs)
        expected = m + math.log(sum(math.exp(x - m) for x in exact_probs))
        got = ctc_sequence_log_prob(lp, T, tgt)
        assert math.isclose(got, expected, rel_tol=1e-4, abs_tol=1e-4)

    # Length shorter than required repeats must return -inf
    assert ctc_sequence_log_prob(lp, 2, [1, 1]) == -math.inf


def test_beam_search_nbest_matches_beam_decode_and_scorer() -> None:
    id_to_char = {0: "<BLANK>", 1: "व", 2: "ब", 3: "ा"}
    char_to_id = {v: k for k, v in id_to_char.items()}
    probs = torch.tensor(
        [
            [[0.05, 0.50, 0.43, 0.02]],
            [[0.10, 0.02, 0.03, 0.85]],
            [[0.90, 0.04, 0.04, 0.02]],
        ],
        dtype=torch.float32,
    )
    lp = torch.log(probs)
    lengths = torch.tensor([3], dtype=torch.long)

    lm_core = CharNgramLM(order=2, vocab_size=4).fit([[1, 3]] * 20)
    lm = InterpolatedCharLM(lm_core, None, char_to_id, real_weight=1.0)

    top1 = beam_search_decode(lp, lengths, id_to_char, beam_width=8, lm=lm, alpha=0.4, beta=0.1)
    nbest = beam_search_nbest(lp, lengths, id_to_char, n_best=3, beam_width=8, lm=lm, alpha=0.4, beta=0.1)
    assert len(nbest) == 1 and len(nbest[0]) >= 2
    assert nbest[0][0].text == top1[0]
    assert nbest[0][0].total_score >= nbest[0][1].total_score

    scored = score_span_candidate(lp[:, 0, :], 3, "बा", 0, 1, "व", char_to_id, lm=lm, alpha=0.4, beta=0.1)
    assert scored["representable"] is True
    assert scored["cand_line"] == "वा"
    assert scored["delta_ctc_lp"] > 0.0


def test_triage_error_capture_and_grouped_verifier() -> None:
    # Build uncertainty records where higher score captures more edits
    records = [
        {"edits": 10, "ref_chars": 40, "u": 0.9},
        {"edits": 8, "ref_chars": 40, "u": 0.7},
        {"edits": 2, "ref_chars": 40, "u": 0.2},
        {"edits": 0, "ref_chars": 40, "u": 0.05},
    ]
    curve = error_capture_curve(records, "u", budgets=(0.25, 0.50))
    assert math.isclose(curve[0]["error_capture_rate"], 10 / 20)
    assert math.isclose(curve[1]["error_capture_rate"], 18 / 20)

    # Also exercise compute_line_uncertainty
    lp = torch.log_softmax(torch.randn(5, 4), dim=-1)
    cands = beam_search_nbest(lp[:, None, :], torch.tensor([5]), {0: "<BLANK>", 1: "क", 2: "ख", 3: "ग"}, n_best=3)[0]
    u = compute_line_uncertainty(cands, seed_predictions=[cands[0].text, "क"], log_probs_1d=lp, length=5)
    assert u["line_length"] == len(cands[0].text)
    assert u["nonblank_entropy"] >= 0.0

    # Synthetic grouped cross-fit verification across 4 documents
    examples = []
    for doc_idx in range(4):
        doc = f"DOC_{doc_idx}"
        for k in range(6):
            pos = k < 3
            examples.append({
                "document": doc,
                "delta_edits": -1 if pos else 1,
                "delta_ctc_lp": 2.5 if pos else -2.5,
                "delta_ctc_per_char": 2.5 if pos else -2.5,
                "delta_lm_lp": 0.6 if pos else -0.4,
                "seed_support_frac": 0.9 if pos else 0.1,
                "beam_support_frac": 0.5 if pos else 0.1,
                "norm_beam_margin": 0.02 if pos else 0.15,
                "edit_len_diff": 0,
                "edit_structure": "MATRA" if pos else "BASE_CHAR",
            })
    res = grouped_cross_fit_evaluate(examples, n_folds=4)
    assert res["auroc"] is not None and res["auroc"] > 0.95
    op = res["default_operating_point"]
    assert op["accepted_beneficial"] == 12
    assert op["accepted_harmful"] == 0
