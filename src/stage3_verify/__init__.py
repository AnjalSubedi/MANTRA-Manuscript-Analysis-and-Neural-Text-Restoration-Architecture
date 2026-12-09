"""MANTRA Stage 3: Evidence-guided selective verification over Devanagari akshara spans."""

from stage3_verify.akshara import (
    DisputedSpan,
    akshara_char_spans,
    apply_span_edit,
    classify_edit_structure,
    extract_disputed_spans,
    segment_aksharas,
)
from stage3_verify.ctc_scorer import (
    BeamCandidate,
    beam_search_nbest,
    ctc_sequence_log_prob,
    score_span_candidate,
)
from stage3_verify.triage import compute_line_uncertainty, error_capture_curve
from stage3_verify.verifier import (
    FEATURE_NAMES,
    SpanEditVerifier,
    grouped_cross_fit_evaluate,
)

__all__ = [
    "BeamCandidate",
    "DisputedSpan",
    "FEATURE_NAMES",
    "SpanEditVerifier",
    "akshara_char_spans",
    "apply_span_edit",
    "beam_search_nbest",
    "classify_edit_structure",
    "compute_line_uncertainty",
    "ctc_sequence_log_prob",
    "error_capture_curve",
    "extract_disputed_spans",
    "grouped_cross_fit_evaluate",
    "score_span_candidate",
    "segment_aksharas",
]
