"""Unit and integration tests for PP-OCRv6 Small, Devanagari orthographic aux head, and mark analytics."""

from __future__ import annotations

import json

import pytest
import torch
import yaml

from stage2_htr.evaluate import main as evaluate_main
from stage2_htr.model import build_model
from stage2_htr.orthography import (
    NUM_AUX_CLASSES,
    ORTHO_TO_ID,
    diplomatic_mark_stats,
    encode_aux_text,
    normalize_sensitivity_text,
    orthographic_tag,
)
from stage2_htr.ppocr_model import PPOCRv6CTC
from stage2_htr.train import CHECKPOINT_VERSION, file_sha256, initialize_from_checkpoint, main as train_main


def test_orthography_tagging_and_generic_control():
    assert orthographic_tag("अ") == "VOWEL_INDEP"
    assert orthographic_tag("क") == "CONSONANT"
    assert orthographic_tag("े") == "MATRA_UPPER"
    assert orthographic_tag("ु") == "MATRA_LOWER"
    assert orthographic_tag("ा") == "MATRA_SIDE"
    assert orthographic_tag("ं") == "NASAL_MOD"
    assert orthographic_tag("्") == "VIRAMA_JOIN"
    assert orthographic_tag("\u200d") == "VIRAMA_JOIN"
    assert orthographic_tag("९") == "DIGIT"
    assert orthographic_tag("।") == "PUNCT_MARK"
    assert orthographic_tag("•") == "PUNCT_MARK"
    assert orthographic_tag(" ") == "SPACE"

    sample = "श्री•कुरुक्षेत्रे १९८५।"
    ortho_ids = encode_aux_text(sample, "orthographic")
    generic_ids = encode_aux_text(sample, "generic_coarse")
    assert len(ortho_ids) == len(sample)
    assert len(generic_ids) == len(sample)
    assert all(1 <= i < NUM_AUX_CLASSES for i in ortho_ids)
    assert all(1 <= i < NUM_AUX_CLASSES for i in generic_ids)
    assert ortho_ids[0] == ORTHO_TO_ID["CONSONANT"]
    assert ortho_ids[1] == ORTHO_TO_ID["VIRAMA_JOIN"]
    # Generic control is deterministic across calls
    assert generic_ids == encode_aux_text(sample, "generic_coarse")


def test_diplomatic_mark_stats_and_sensitivity_norm():
    refs = ["श्री•नेपाल्‌१९८५।"]
    preds = ["श्री•नेपाल१९८५"]  # drops virama and danda
    stats = diplomatic_mark_stats(preds, refs)
    assert stats["matra_side"]["reference_count"] == 2  # ी, ा
    assert stats["matra_side"]["retained"] == 2
    assert stats["matra_upper"]["reference_count"] == 1  # े
    assert stats["matra_upper"]["retained"] == 1
    assert stats["virama"]["reference_count"] == 2  # in श्र and ल्
    assert stats["virama"]["retained"] == 1
    assert stats["danda"]["reference_count"] == 1
    assert stats["danda"]["retained"] == 0
    assert stats["digit"]["reference_count"] == 4
    assert stats["digit"]["retained"] == 4
    assert normalize_sensitivity_text("श्री \u200c नेपाल") == "श्रीनेपाल"


@pytest.mark.parametrize("aux_mode", ["none", "orthographic", "generic_coarse"])
def test_ppocrv6_forward_and_backward(aux_mode):
    model = PPOCRv6CTC(num_classes=16, image_height=64, variant="tiny", aux_mode=aux_mode)
    images = torch.rand(2, 1, 64, 160)
    widths = torch.tensor([120, 160], dtype=torch.long)

    log_probs, lengths, aux_log_probs = model(images, widths, return_aux=True)
    assert log_probs.shape[1:] == (2, 16)
    assert lengths.dtype == torch.long
    assert lengths.tolist() == [15, 20]
    torch.testing.assert_close(log_probs.exp().sum(dim=-1), torch.ones_like(log_probs[..., 0]), atol=1e-4, rtol=1e-4)

    loss = -log_probs.mean()
    if aux_mode == "none":
        assert aux_log_probs is None
    else:
        assert aux_log_probs is not None
        assert aux_log_probs.shape == (log_probs.shape[0], 2, NUM_AUX_CLASSES)
        loss = loss - 0.3 * aux_log_probs.mean()
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_ppocrv6_init_from_expands_vocab_and_adds_ortho_head(tmp_path):
    source_options = {
        "architecture": "ppocrv6",
        "variant": "small",
        "num_classes": 4,
        "image_height": 64,
        "aux_mode": "none",
    }
    source_vocab = {0: "<BLANK>", 1: "क", 2: "ख", 3: "ग"}
    source = build_model(source_options)
    ckpt = tmp_path / "best.pt"
    torch.save({
        "format_version": CHECKPOINT_VERSION,
        "model_options": source_options,
        "id_to_char": source_vocab,
        "model_state_dict": source.state_dict(),
    }, ckpt)

    target_options = {
        "architecture": "ppocrv6",
        "variant": "small",
        "num_classes": 6,
        "image_height": 64,
        "aux_mode": "orthographic",
    }
    target_vocab = {**source_vocab, 4: "•", 5: "\\"}
    target = build_model(target_options)
    extra_rows = target.recognizer.head.fc.weight[4:].detach().clone()
    aux_w = target.aux_head.weight.detach().clone()

    digest = initialize_from_checkpoint(target, ckpt, target_options, target_vocab)
    assert digest == file_sha256(ckpt)
    torch.testing.assert_close(
        target.recognizer.head.fc.weight[:4], source.recognizer.head.fc.weight, rtol=0, atol=0
    )
    torch.testing.assert_close(target.recognizer.head.fc.weight[4:], extra_rows, rtol=0, atol=0)
    torch.testing.assert_close(target.aux_head.weight, aux_w, rtol=0, atol=0)


def test_ppocrv6_ortho_train_and_evaluate_end_to_end(data_files, tmp_path):
    image, manifest, config, _ = data_files
    train = manifest([
        {"image_path": image(f"tr{i}.png", width=w, height=64).name, "text": t,
         "width": w, "height": 64, "document": "DOC_1"}
        for i, (w, t) in enumerate([(80, "कक"), (96, "ख"), (88, "क ख"), (104, "खक")])
    ])
    val = manifest([
        {"image_path": image(f"va{i}.png", width=w, height=64).name, "text": t,
         "split": "val", "width": w, "height": 64, "document": f"DOC_V{i}"}
        for i, (w, t) in enumerate([(80, "खख"), (96, "ख क")])
    ], "val.csv")
    test = manifest([
        {"image_path": image("te0.png", width=96, height=64).name, "text": "क ख",
         "split": "test", "width": 96, "height": 64, "document": "DOC_T1"}
    ], "test.csv")
    data_cfg_path = config(train)
    data_cfg = yaml.safe_load(data_cfg_path.read_text(encoding="utf-8"))
    data_cfg["paths"].update(manifest_val=str(val), manifest_test=str(test))
    data_cfg["dataset"]["invert_image"] = True
    data_cfg_path.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")

    train_cfg = tmp_path / "ppocr_ortho.yaml"
    train_cfg.write_text(yaml.safe_dump({
        "architecture": "ppocrv6", "variant": "tiny", "aux_mode": "orthographic", "aux_weight": 0.3,
        "seed": 42, "epochs": 1, "learning_rate": 0.001, "weight_decay": 0.0,
        "gradient_clip": 5.0, "width_bucket_batches": 2, "checkpoint_every_steps": 2, "log_every_steps": 2,
    }), encoding="utf-8")

    run_dir = tmp_path / "run_ortho"
    eval_dir = tmp_path / "eval_test"
    old_threads = torch.get_num_threads()
    try:
        assert train_main([
            "--config", str(train_cfg), "--data-config", str(data_cfg_path),
            "--data-root", str(tmp_path), "--output-dir", str(run_dir),
            "--device", "cpu", "--threads", "1", "--workers", "0", "--batch-size", "2",
        ]) == 0
        assert (run_dir / "best.pt").is_file()

        evaluate_main([
            "--checkpoint", str(run_dir / "best.pt"), "--output-dir", str(eval_dir),
            "--data-config", str(data_cfg_path), "--data-root", str(tmp_path),
            "--manifest", str(test), "--device", "cpu", "--threads", "1", "--workers", "0",
        ])
        metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
        assert metrics["scored_lines"] == 1
        assert metrics["scored_manuscripts"] == 1
        assert "DOC_T1" in metrics["per_manuscript_cer"]
        assert metrics["manuscript_macro_cer"] is not None
        assert metrics["normalized_cer"] is not None
        assert "diplomatic_mark_retention" in metrics
    finally:
        torch.set_num_threads(old_threads)
