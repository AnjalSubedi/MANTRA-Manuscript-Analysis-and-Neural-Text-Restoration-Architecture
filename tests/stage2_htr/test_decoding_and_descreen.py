"""Tests for automatic halftone descreening, train-only char n-gram LM, and CTC beam search."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from stage2_htr.ctc import beam_search_decode, greedy_decode
from stage2_htr.lm import CharNgramLM, InterpolatedCharLM, build_train_only_char_lm
from stage2_htr.transforms import descreen_halftone_image, is_halftone_dithered


def test_halftone_detection_and_descreening() -> None:
    # 1-bit checkerboard dithered background + ink stroke (2 unique levels, high jump density)
    yy, xx = np.indices((64, 192))
    checker = (((xx + yy) % 2) * 255).astype(np.uint8)
    checker[20:44, 40:150] = 0
    dither_img = Image.fromarray(checker, mode="L")
    assert is_halftone_dithered(dither_img) is True
    smoothed, changed = descreen_halftone_image(dither_img)
    assert changed is True
    assert is_halftone_dithered(smoothed) is False
    assert len(np.unique(np.asarray(smoothed))) > 10

    # Smooth grayscale scan should remain completely untouched
    grad = np.linspace(30, 230, 64 * 192, dtype=np.uint8).reshape(64, 192)
    gray_img = Image.fromarray(grad, mode="L")
    assert is_halftone_dithered(gray_img) is False
    out_gray, changed_gray = descreen_halftone_image(gray_img)
    assert changed_gray is False
    assert out_gray is gray_img

    # Clean solid binary rectangle (large blocks, very low jump density) should not trigger
    solid = np.full((64, 192), 255, dtype=np.uint8)
    solid[16:48, 30:160] = 0
    solid_img = Image.fromarray(solid, mode="L")
    assert is_halftone_dithered(solid_img) is False
    out_solid, changed_solid = descreen_halftone_image(solid_img)
    assert changed_solid is False
    assert out_solid is solid_img


def test_char_ngram_lm_probabilities_roundtrip_and_guardrail(tmp_path: Path) -> None:
    charset_path = tmp_path / "charset.json"
    chars = ["<BLANK>", "क", "ख", "ग", "म", " "]
    charset = {
        "num_classes": len(chars),
        "char_to_id": {c: i for i, c in enumerate(chars)},
        "id_to_char": {str(i): c for i, c in enumerate(chars)},
    }
    charset_path.write_text(json.dumps(charset, ensure_ascii=False), encoding="utf-8")

    real_csv = tmp_path / "train.csv"
    real_csv.write_text("line_id,text\nl1,कखग\nl2,कखग\nl3,कख म\n", encoding="utf-8")
    synth_csv = tmp_path / "synth_train.csv"
    synth_csv.write_text("line_id,text\ns1,कखग कखग\n", encoding="utf-8")

    lm = build_train_only_char_lm(real_csv, synth_csv, charset_path, order=3, real_weight=0.6)
    # Witten-Bell probabilities over all non-blank tokens sum to 1.0
    total_prob = sum(lm.real_lm.prob((1, 2), tok) for tok in range(1, len(chars)))
    assert math.isclose(total_prob, 1.0, rel_tol=1e-6, abs_tol=1e-6)
    assert lm.log_prob((1, 2), 3) > lm.log_prob((1, 2), 4)

    # Space probability stays governed by real_lm without crashing when synth has no spaces
    p_space = lm.log_prob((1, 2), 5)
    assert math.isfinite(p_space)

    # Save / load round-trip preserves exact scores
    saved_path = lm.save(tmp_path / "lm.pkl")
    loaded = InterpolatedCharLM.load(saved_path)
    assert math.isclose(loaded.log_prob((1, 2), 3), lm.log_prob((1, 2), 3), rel_tol=1e-9)

    # Reject validation or test manifests
    val_csv = tmp_path / "val.csv"
    val_csv.write_text("line_id,text\nv1,कखग\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-train manifest"):
        build_train_only_char_lm(val_csv, None, charset_path)

    test_csv = tmp_path / "test_unexposed.csv"
    test_csv.write_text("line_id,text\nt1,कखग\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-train manifest"):
        build_train_only_char_lm(real_csv, test_csv, charset_path)


def test_beam_search_decode_matches_greedy_and_uses_lm() -> None:
    id_to_char = {0: "<BLANK>", 1: "क", 2: "ख", 3: "ग"}
    # Build near-uniform logits where t=0 picks 'क', t=1 is a near tie between 'ख' (-0.70) and 'ग' (-0.68)
    probs = torch.tensor(
        [
            [[0.05, 0.90, 0.03, 0.02]],
            [[0.05, 0.02, 0.45, 0.48]],
            [[0.94, 0.02, 0.02, 0.02]],
        ],
        dtype=torch.float32,
    )
    log_probs = torch.log(probs)
    lengths = torch.tensor([3], dtype=torch.long)

    greedy_out = greedy_decode(log_probs, lengths, id_to_char)
    assert greedy_out == ["कग"]
    assert beam_search_decode(log_probs, lengths, id_to_char, beam_width=1, alpha=0.0, beta=0.0) == greedy_out

    # Fit an LM strongly favoring 'कख' over 'कग'
    lm_core = CharNgramLM(order=2, vocab_size=4).fit([[1, 2]] * 50)
    lm = InterpolatedCharLM(lm_core, None, {v: k for k, v in id_to_char.items()}, real_weight=1.0)
    beam_lm_out = beam_search_decode(log_probs, lengths, id_to_char, beam_width=8, lm=lm, alpha=1.0, beta=0.0)
    assert beam_lm_out == ["कख"]
