"""Unit and integration tests for PP-OCRv6 Small, Devanagari orthographic aux head, and mark analytics."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch
import yaml

from stage2_htr.augment import augment_line_tensor
from stage2_htr.dataset import HTRLineDataset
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
from stage2_htr.train import (
    CHECKPOINT_VERSION,
    bucket_batches,
    compute_step_lr,
    file_sha256,
    initialize_from_checkpoint,
    main as train_main,
)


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


def test_ppocrv6_gtc_forward_backward_and_vocab_expansion(tmp_path):
    source_options = {
        "architecture": "ppocrv6",
        "variant": "tiny",
        "num_classes": 4,
        "image_height": 64,
        "aux_mode": "none",
        "use_gtc": True,
    }
    source_vocab = {0: "<BLANK>", 1: "क", 2: "ख", 3: "ग"}
    source = build_model(source_options)
    images = torch.rand(2, 1, 64, 160)
    widths = torch.tensor([120, 160], dtype=torch.long)
    log_probs, out_lens, aux_log_probs, feat, mask = source.forward_train(images, widths, return_aux=False)
    assert aux_log_probs is None
    assert log_probs.shape[1:] == (2, 4)
    gtc_loss = source.compute_gtc_loss(
        feat, mask, torch.tensor([1, 2, 3, 1], dtype=torch.long), torch.tensor([2, 2], dtype=torch.long),
    )
    assert torch.isfinite(gtc_loss)
    (gtc_loss - log_probs.mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in source.parameters())

    ckpt = tmp_path / "best_gtc.pt"
    torch.save({
        "format_version": CHECKPOINT_VERSION,
        "model_options": source_options,
        "id_to_char": source_vocab,
        "model_state_dict": source.state_dict(),
    }, ckpt)

    target_options = {**source_options, "num_classes": 6, "aux_mode": "orthographic"}
    target_vocab = {**source_vocab, 4: "•", 5: "\\"}
    target = build_model(target_options)
    initialize_from_checkpoint(target, ckpt, target_options, target_vocab)
    # Character rows (0..3) and shifted BOS/EOS rows ([4:6] -> [6:8]) must be preserved
    torch.testing.assert_close(
        target.nrtr_head.embedding.embedding.weight[:4],
        source.nrtr_head.embedding.embedding.weight[:4],
        rtol=0, atol=0,
    )
    torch.testing.assert_close(
        target.nrtr_head.embedding.embedding.weight[6:8],
        source.nrtr_head.embedding.embedding.weight[4:6],
        rtol=0, atol=0,
    )
    torch.testing.assert_close(
        target.nrtr_head.tgt_word_prj.weight[6:8],
        source.nrtr_head.tgt_word_prj.weight[4:6],
        rtol=0, atol=0,
    )


def test_pad_horizontal_and_width_stride_filter(data_files):
    image, manifest, _, charset = data_files
    # At h=64, narrow (w=24) -> T=3 without pad (shortfall for "ककक"=3), T=(24+32)//8=7 with pad=16
    p = manifest([
        {"image_path": str(image("tight.png", width=24, height=64)), "text": "ककक"},
        {"image_path": str(image("ok.png", width=80, height=64)), "text": "क"},
        {"image_path": str(image("impossible.png", width=16, height=64)), "text": "कखकखकखकखकख"},
    ])
    ds_padded = HTRLineDataset(p, charset, image_height=64, pad_horizontal=16, width_stride=8)
    assert len(ds_padded) == 2
    assert len(ds_padded.skipped_rows) == 1
    assert ds_padded.skipped_rows[0]["reason"] == "ctc_width_stride"
    sample = ds_padded[0]
    assert sample["image"].shape == (1, 64, 56)
    assert sample["processed_width"] == 56


def test_augmentation_shape_range_and_cosine_dashboard(data_files, tmp_path):
    torch.manual_seed(0)
    for inv in (True, False):
        x = torch.rand(1, 96, 160)
        y = augment_line_tensor(x, invert=inv, p=1.0, max_ops=8)
        assert y.shape == x.shape
        assert y.dtype == x.dtype
        assert torch.isfinite(y).all()
        assert (y >= 0.0).all() and (y <= 1.0).all()

    assert compute_step_lr(0, 100, base_lr=1e-3, schedule="cosine", warmup_steps=10, min_lr=1e-5) == pytest.approx(1e-4)
    assert compute_step_lr(9, 100, base_lr=1e-3, schedule="cosine", warmup_steps=10, min_lr=1e-5) == pytest.approx(1e-3)
    assert compute_step_lr(99, 100, base_lr=1e-3, schedule="cosine", warmup_steps=10, min_lr=1e-5) < 1e-4

    image, manifest, config, _ = data_files
    train = manifest([
        {"image_path": image(f"atr{i}.png", width=96, height=64).name, "text": t,
         "width": 96, "height": 64, "document": "DOC_1"}
        for i, t in enumerate(["कक", "ख", "क ख", "खक"])
    ])
    val = manifest([
        {"image_path": image(f"ava{i}.png", width=96, height=64).name, "text": t,
         "split": "val", "width": 96, "height": 64, "document": f"DOC_V{i}"}
        for i, t in enumerate(["खख", "ख क"])
    ], "val.csv")
    test = manifest([
        {"image_path": image("ate0.png", width=96, height=64).name, "text": "क ख",
         "split": "test", "width": 96, "height": 64, "document": "DOC_T1"}
    ], "test.csv")
    data_cfg_path = config(train)
    data_cfg = yaml.safe_load(data_cfg_path.read_text(encoding="utf-8"))
    data_cfg["paths"].update(manifest_val=str(val), manifest_test=str(test))
    data_cfg["dataset"].update(invert_image=True, augment=True, pad_horizontal=16, width_stride=8)
    data_cfg_path.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")

    train_cfg = tmp_path / "ppocr_gtc_aug.yaml"
    train_cfg.write_text(yaml.safe_dump({
        "architecture": "ppocrv6", "variant": "tiny", "aux_mode": "orthographic", "aux_weight": 0.3,
        "use_gtc": True, "schedule": "cosine", "warmup_steps": 1, "min_lr": 0.0001, "amp": False,
        "seed": 42, "epochs": 1, "learning_rate": 0.001, "weight_decay": 0.0001,
        "gradient_clip": 5.0, "width_bucket_batches": 2, "checkpoint_every_steps": 2, "log_every_steps": 1,
    }), encoding="utf-8")

    run_dir = tmp_path / "ppocr_ortho_seed42"
    eval_dir = run_dir / "eval_test_unexposed"
    old_threads = torch.get_num_threads()
    try:
        assert train_main([
            "--config", str(train_cfg), "--data-config", str(data_cfg_path),
            "--data-root", str(tmp_path), "--output-dir", str(run_dir),
            "--device", "cpu", "--threads", "1", "--workers", "0", "--batch-size", "2",
        ]) == 0
        assert (run_dir / "progress.jsonl").is_file()
        evaluate_main([
            "--checkpoint", str(run_dir / "best.pt"), "--output-dir", str(eval_dir),
            "--data-config", str(data_cfg_path), "--data-root", str(tmp_path),
            "--manifest", str(test), "--device", "cpu", "--threads", "1", "--workers", "0",
        ])
    finally:
        torch.set_num_threads(old_threads)

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from render_stage2_dashboard import render_dashboard

    html_path, md_path = render_dashboard([tmp_path], tmp_path)
    assert "<svg" in html_path.read_text(encoding="utf-8")
    assert "ppocr_ortho" in md_path.read_text(encoding="utf-8")


def test_max_batch_width_bucketing_and_trust_manifest_dimensions(data_files):
    widths = [40, 60, 120, 180, 260, 50, 90]
    batches = bucket_batches(widths, batch_size=4, bucket_size=7, seed=42, max_batch_width=200)
    assert sorted(i for b in batches for i in b) == list(range(len(widths)))
    for b in batches:
        assert 1 <= len(b) <= 4
        if len(b) > 1:
            assert len(b) * max(widths[i] for i in b) <= 200

    image, manifest, _, charset = data_files
    p = manifest([
        {"image_path": str(image("tight.png", width=24, height=64)), "text": "ककक", "width": "24", "height": "64"},
        {"image_path": str(image("ok.png", width=80, height=64)), "text": "क", "width": "80", "height": "64"},
        {"image_path": str(image("imp.png", width=16, height=64)), "text": "कखकखकखकखकख", "width": "16", "height": "64"},
    ])
    ds = HTRLineDataset(
        p, charset, image_height=64, pad_horizontal=16, width_stride=8, trust_manifest_dimensions=True,
    )
    assert len(ds) == 2
    assert len(ds.skipped_rows) == 1
    assert ds.skipped_rows[0]["reason"] == "ctc_width_stride"


def test_collate_pad_to_multiple_64_and_ppocr_lengths() -> None:
    from stage2_htr.collate import htr_collate_fn

    sample_a = {
        "image": torch.ones((1, 64, 97), dtype=torch.float32),
        "label": torch.tensor([1, 2, 3], dtype=torch.long),
        "label_length": 3,
        "processed_width": 97,
        "text": "अआइ",
        "image_path": "a.png",
        "line_id": "a",
        "document": "doc1",
        "domain": "synthetic",
        "degradation_profile": "clean",
        "difficulty_bucket": "clean",
    }
    sample_b = {
        "image": torch.ones((1, 64, 130), dtype=torch.float32),
        "label": torch.tensor([1, 2], dtype=torch.long),
        "label_length": 2,
        "processed_width": 130,
        "text": "अआ",
        "image_path": "b.png",
        "line_id": "b",
        "document": "doc1",
        "domain": "synthetic",
        "degradation_profile": "clean",
        "difficulty_bucket": "clean",
    }
    batch = htr_collate_fn([sample_a, sample_b], pad_value=1.0, pad_to_multiple=64)
    assert batch["images"].shape == (2, 1, 64, 192)
    assert batch["processed_widths"].tolist() == [97, 130]

    model = PPOCRv6CTC(num_classes=16, image_height=64, variant="tiny", aux_mode="none")
    log_probs, lengths, _ = model(batch["images"], batch["processed_widths"], return_aux=True)
    assert log_probs.shape == (192 // 8, 2, 16)
    assert lengths.tolist() == [97 // 8, 130 // 8]


def test_scribe_v2_augmentation_profile(data_files, tmp_path):
    from stage2_htr.config import dataset_options, load_data_config

    torch.manual_seed(7)
    for inv in (True, False):
        x = torch.rand(1, 96, 160)
        y = augment_line_tensor(x, invert=inv, p=1.0, max_ops=10, profile="scribe_v2")
        assert y.shape == x.shape
        assert y.dtype == x.dtype
        assert torch.isfinite(y).all()
        assert (y >= 0.0).all() and (y <= 1.0).all()

    with pytest.raises(ValueError, match="Unknown augmentation profile"):
        augment_line_tensor(torch.rand(1, 32, 64), profile="unknown_profile")

    image, manifest, config, _ = data_files
    m = manifest([{"image_path": image("sv2.png", width=80, height=96).name, "text": "क"}])
    cfg_path = config(m)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["dataset"].update(descreen_halftone=True, aug_profile="scribe_v2")
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    loaded = load_data_config(cfg_path, project_root=tmp_path)
    opts = dataset_options(loaded)
    assert opts["descreen_halftone"] is True
    assert opts["aug_profile"] == "scribe_v2"

    cfg["dataset"]["aug_profile"] = "invalid_profile"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset.aug_profile"):
        load_data_config(cfg_path, project_root=tmp_path)


def test_initialize_from_kraken_safetensors(tmp_path):
    from safetensors.torch import save_file

    src_options = {
        "architecture": "ppocrv6",
        "variant": "small",
        "num_classes": 5,
        "image_height": 96,
        "aux_mode": "none",
        "use_gtc": False,
    }
    source = build_model(src_options)
    with torch.no_grad():
        source.recognizer.head.fc.bias.copy_(torch.tensor([1.75, -0.2, 0.1, -0.05, 0.3]))
    ident = "midf-test-uuid"
    tensors = {
        f"{ident}.nn.{k.removeprefix('recognizer.')}": v.detach().cpu().contiguous()
        for k, v in source.state_dict().items()
        if k.startswith("recognizer.")
    }
    kraken_meta = json.dumps({
        ident: {
            "variant": "small",
            "height": 96,
            "num_classes": 5,
            "codec": {"क": [1], "ख": [2], "अ": [3]},
        }
    })
    sf_path = tmp_path / "synthetic_midf.safetensors"
    save_file(tensors, str(sf_path), metadata={"kraken_meta": kraken_meta})

    tgt_options = {
        "architecture": "ppocrv6",
        "variant": "small",
        "num_classes": 7,
        "image_height": 96,
        "aux_mode": "orthographic",
        "use_gtc": True,
    }
    target = build_model(tgt_options)
    tgt_vocab = {0: "<BLANK>", 1: "ग", 2: "ख", 3: "घ", 4: "क", 5: "•", 6: "\\"}
    sha = initialize_from_checkpoint(target, sf_path, tgt_options, tgt_vocab)
    assert len(sha) == 64

    # Blank + remapped rows (क: 1->4, ख: 2->2) must match source weights and biases exactly.
    src_w = source.recognizer.head.fc.weight
    src_b = source.recognizer.head.fc.bias
    tgt_w = target.recognizer.head.fc.weight
    tgt_b = target.recognizer.head.fc.bias
    torch.testing.assert_close(tgt_w[0], src_w[0], rtol=0, atol=0)
    torch.testing.assert_close(tgt_w[4], src_w[1], rtol=0, atol=0)
    torch.testing.assert_close(tgt_w[2], src_w[2], rtol=0, atol=0)
    assert float(tgt_b[0].detach()) == pytest.approx(1.75)
    assert float(tgt_b[4].detach()) == pytest.approx(-0.2)
    assert float(tgt_b[2].detach()) == pytest.approx(0.1)
    # Unmapped character bias defaults to source non-blank median.
    expected_median = float(src_b[1:].median().item())
    assert float(tgt_b[1].detach()) == pytest.approx(expected_median)
    assert float(tgt_b[3].detach()) == pytest.approx(expected_median)

    real_midf = Path(__file__).resolve().parents[2] / "outputs/recognizer_selection/models/midf/model.safetensors"
    real_charset = Path(__file__).resolve().parents[2] / "data/verified_manuscript_lines/splits/research_v1/charset_stage2_unified.json"
    if real_midf.is_file() and real_charset.is_file():
        charset_data = json.loads(real_charset.read_text(encoding="utf-8"))
        id_to_char = {int(k): v for k, v in charset_data["id_to_char"].items()}
        real_opts = {**tgt_options, "num_classes": len(id_to_char)}
        real_model = build_model(real_opts)
        initialize_from_checkpoint(real_model, real_midf, real_opts, id_to_char)
        assert float(real_model.recognizer.head.fc.bias[0].detach()) == pytest.approx(1.763468, abs=1e-4)


def test_train_ema_and_backbone_lr_scale_resume(data_files, tmp_path):
    from stage2_htr.train import build_optimizer_params

    model = build_model({
        "architecture": "ppocrv6", "variant": "tiny", "num_classes": 6,
        "image_height": 64, "aux_mode": "orthographic", "use_gtc": True,
    })
    groups = build_optimizer_params(model, weight_decay=0.0005, backbone_lr_scale=0.4)
    scales = {g["lr_scale"] for g in groups}
    assert scales == {0.4, 1.0}

    image, manifest, config, _ = data_files
    train = manifest([
        {"image_path": image(f"etr{i}.png", width=96, height=64).name, "text": t,
         "width": 96, "height": 64, "document": "DOC_1"}
        for i, t in enumerate(["कक", "ख", "क ख", "खक"])
    ])
    val = manifest([
        {"image_path": image(f"eva{i}.png", width=96, height=64).name, "text": t,
         "split": "val", "width": 96, "height": 64, "document": f"DOC_V{i}"}
        for i, t in enumerate(["खख", "ख क"])
    ], "val.csv")
    data_cfg_path = config(train)
    data_cfg = yaml.safe_load(data_cfg_path.read_text(encoding="utf-8"))
    data_cfg["paths"].update(manifest_val=str(val), manifest_test=str(val))
    data_cfg["dataset"].update(
        invert_image=True, augment=True, aug_profile="scribe_v2",
        descreen_halftone=True, pad_horizontal=16, width_stride=8,
    )
    data_cfg_path.write_text(yaml.safe_dump(data_cfg), encoding="utf-8")

    train_cfg = tmp_path / "ppocr_ema.yaml"
    train_cfg.write_text(yaml.safe_dump({
        "architecture": "ppocrv6", "variant": "tiny", "aux_mode": "orthographic", "aux_weight": 0.3,
        "use_gtc": True, "schedule": "cosine", "warmup_steps": 1, "min_lr": 0.00001, "amp": False,
        "ema_decay": 0.9, "backbone_lr_scale": 0.4,
        "seed": 42, "epochs": 1, "learning_rate": 0.001, "weight_decay": 0.0005,
        "gradient_clip": 5.0, "width_bucket_batches": 2, "checkpoint_every_steps": 2, "log_every_steps": 1,
    }), encoding="utf-8")

    run_dir = tmp_path / "ppocr_ortho_v2_seed42"
    old_threads = torch.get_num_threads()
    try:
        assert train_main([
            "--config", str(train_cfg), "--data-config", str(data_cfg_path),
            "--data-root", str(tmp_path), "--output-dir", str(run_dir),
            "--device", "cpu", "--threads", "1", "--workers", "0", "--batch-size", "2",
        ]) == 0
        last_ckpt = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        best_ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        assert last_ckpt.get("ema_state_dict") is not None
        assert best_ckpt["model_state_dict"]["recognizer.head.fc2.weight"].shape == (
            last_ckpt["ema_state_dict"]["recognizer.head.fc2.weight"].shape
        )
        torch.testing.assert_close(
            best_ckpt["model_state_dict"]["recognizer.head.fc2.weight"],
            last_ckpt["ema_state_dict"]["recognizer.head.fc2.weight"],
            rtol=0, atol=0,
        )

        # Resume into epoch 2 using saved EMA state.
        assert train_main([
            "--config", str(train_cfg), "--data-config", str(data_cfg_path),
            "--data-root", str(tmp_path), "--output-dir", str(run_dir),
            "--resume", str(run_dir / "last.pt"), "--epochs", "2",
            "--device", "cpu", "--threads", "1", "--workers", "0", "--batch-size", "2",
        ]) == 0
    finally:
        torch.set_num_threads(old_threads)

