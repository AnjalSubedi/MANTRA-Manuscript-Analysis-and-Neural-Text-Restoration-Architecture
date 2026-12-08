"""Build locked manuscript-grouped research splits and run leakage, charset, and CTC audits.

Reads the clean exported manifest (``data/verified_manuscript_lines/manifest.csv``) and an
explicit grouping/split specification (``configs/manuscripts/research_split_v1.json``),
verifies every crop SHA-256 and zero-leakage invariant, audits overlap with
``MANTRA-Synth100k``, builds the unified Stage 2 character vocabulary, and writes
locked split CSVs and machine-readable audit reports.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import unicodedata


DEFAULT_MANIFEST = Path("data/verified_manuscript_lines/manifest.csv")
DEFAULT_CONFIG = Path("configs/manuscripts/research_split_v1.json")
DEFAULT_SYNTH_DIR = Path("data/stage2_htr/releases/label_review_v1")
DEFAULT_OUTPUT = Path("data/verified_manuscript_lines/splits/research_v1")

SPLIT_COLUMNS = (
    "line_id",
    "document",
    "page_id",
    "group_id",
    "archive_family",
    "split",
    "image_path",
    "text",
    "width",
    "height",
    "width_at_96px",
    "min_ctc_steps",
    "ctc_feasible_stride8",
    "within_2560px_at_96px",
    "crop_sha256",
    "previous_pilot_split",
    "external_exposure",
    "verification_method",
)

DOC_GROUP_COLUMNS = (
    "document",
    "group_id",
    "archive_family",
    "split",
    "line_count",
    "pilot_splits",
    "external_exposure",
    "group_rationale",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_for_overlap(text: str) -> str:
    """NFC-normalize and strip whitespace and Unicode format controls (Cf)."""
    s = unicodedata.normalize("NFC", text)
    return "".join(
        ch for ch in s if not ch.isspace() and unicodedata.category(ch) != "Cf"
    )


def archive_family_of(document: str) -> str:
    prefix = document.split("_", 1)[0]
    if prefix in {"DNA", "EAP760", "CISAPANI", "MUSTANG", "AN102", "JOSHI", "Tsum"}:
        return prefix
    if prefix == "K":
        return "K"
    if prefix in {"E", "L", "LD", "PD", "PN"}:
        return "Archive_ELP"
    return prefix


def ctc_geometry(width: int, height: int, text: str, target_height: int = 96, pad: int = 16, stride: int = 8) -> tuple[int, int, bool, bool]:
    width_at_h = round(width * target_height / max(height, 1)) + 2 * pad
    min_steps = len(text) + sum(1 for a, b in zip(text, text[1:]) if a == b)
    steps = width_at_h // stride
    return width_at_h, min_steps, steps >= min_steps, width_at_h <= 2560


def resolve_group_assignments(
    documents: set[str], config: dict
) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Map every document to (group_id, split, rationale) and enforce disjointness."""
    doc_to_group: dict[str, str] = {}
    group_rationale: dict[str, str] = {}

    for group_id, spec in config.get("multi_document_groups", {}).items():
        rationale = spec.get("rationale", "")
        group_rationale[group_id] = rationale
        for doc in spec["documents"]:
            if doc in doc_to_group:
                raise ValueError(f"Document {doc} listed in multiple groups: {doc_to_group[doc]}, {group_id}")
            if doc not in documents:
                raise ValueError(f"Configured document {doc} (group {group_id}) not found in manifest")
            doc_to_group[doc] = group_id

    for doc in sorted(documents):
        if doc not in doc_to_group:
            gid = f"doc:{doc}"
            doc_to_group[doc] = gid
            group_rationale[gid] = "Independent singleton manuscript."

    all_groups = set(doc_to_group.values())
    split_assignments = config.get("split_assignments", {})
    val_groups = set(split_assignments.get("val", []))
    test_groups = set(split_assignments.get("test", []))

    overlap = val_groups & test_groups
    if overlap:
        raise ValueError(f"Groups assigned to both val and test: {sorted(overlap)}")
    unknown = (val_groups | test_groups) - all_groups
    if unknown:
        raise ValueError(f"Unknown groups in split_assignments: {sorted(unknown)}")

    group_to_split: dict[str, str] = {}
    for gid in sorted(all_groups):
        if gid in val_groups:
            group_to_split[gid] = "val"
        elif gid in test_groups:
            group_to_split[gid] = "test"
        else:
            group_to_split[gid] = "train"

    doc_to_split = {doc: group_to_split[gid] for doc, gid in doc_to_group.items()}
    return doc_to_group, doc_to_split, group_rationale


def load_synth_vocab_and_lines(synth_dir: Path | None) -> tuple[list[str], list[tuple[str, str]]]:
    """Load Synth100k character list and (split_file, text) lines if available."""
    if synth_dir is None or not synth_dir.exists():
        return [], []
    vocab_path = synth_dir / "vocab" / "charset_synth100k.json"
    vocab_chars: list[str] = []
    if vocab_path.is_file():
        vdata = json.loads(vocab_path.read_text(encoding="utf-8"))
        vocab_chars = list(vdata.get("characters", []))

    synth_lines: list[tuple[str, str]] = []
    manifests_dir = synth_dir / "manifests"
    if manifests_dir.is_dir():
        for name in ("htr_train.csv", "htr_val.csv", "htr_test.csv"):
            mf = manifests_dir / name
            if not mf.is_file():
                continue
            with mf.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    text = row.get("text") or row.get("label") or ""
                    synth_lines.append((name, text))
    return vocab_chars, synth_lines


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(columns))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in columns})


def build_research_splits(
    manifest_csv: Path,
    config_json: Path,
    output_dir: Path,
    synth_dir: Path | None = None,
    root: Path | None = None,
    verify_images: bool = True,
) -> dict:
    """Build manuscript-grouped research splits and run full Stage 1 audits."""
    project_root = (root or Path.cwd()).resolve()
    manifest_path = manifest_csv if manifest_csv.is_absolute() else project_root / manifest_csv
    config_path = config_json if config_json.is_absolute() else project_root / config_json
    out_dir = output_dir if output_dir.is_absolute() else project_root / output_dir
    synth_path = None
    if synth_dir is not None:
        synth_path = synth_dir if synth_dir.is_absolute() else project_root / synth_dir

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        raw_rows = list(csv.DictReader(f))
    if not raw_rows:
        raise ValueError(f"Empty manifest: {manifest_path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    documents = {r["document"].strip() for r in raw_rows}
    doc_to_group, doc_to_split, group_rationale = resolve_group_assignments(documents, config)
    exposure_map = config.get("external_exposure", {})

    # Enforce backwards-compatible pilot split invariants:
    # pilot val/test lines must never land in train; pilot train lines must never land in val/test.
    for r in raw_rows:
        pilot = (r.get("previous_pilot_split") or "").strip()
        assigned = doc_to_split[r["document"].strip()]
        if pilot == "test" and assigned != "test":
            raise ValueError(f"Pilot-test line {r['line_id']} assigned to {assigned!r} instead of 'test'")
        if pilot == "val" and assigned == "train":
            raise ValueError(f"Pilot-val line {r['line_id']} leaked into 'train'")
        if pilot == "train" and assigned != "train":
            raise ValueError(f"Pilot-train line {r['line_id']} assigned to {assigned!r} instead of 'train'")

    enriched: list[dict[str, object]] = []
    seen_line_ids: set[str] = set()
    sha_to_splits: dict[str, set[str]] = defaultdict(set)
    non_nfc_lines = 0

    for r in raw_rows:
        line_id = r["line_id"].strip()
        if line_id in seen_line_ids:
            raise ValueError(f"Duplicate line_id: {line_id}")
        seen_line_ids.add(line_id)

        doc = r["document"].strip()
        text = r["text"]
        if unicodedata.normalize("NFC", text) != text:
            non_nfc_lines += 1

        img_rel = Path(r["image_path"].strip())
        img_abs = img_rel if img_rel.is_absolute() else project_root / img_rel
        expected_sha = r["crop_sha256"].strip()
        if verify_images:
            if not img_abs.is_file():
                raise FileNotFoundError(f"Missing crop image for {line_id}: {img_abs}")
            actual_sha = sha256_file(img_abs)
            if expected_sha and actual_sha != expected_sha:
                raise ValueError(f"SHA-256 mismatch for {line_id}: expected {expected_sha}, got {actual_sha}")

        w, h = int(r["width"]), int(r["height"])
        w96, min_ctc, ctc_ok, w_ok = ctc_geometry(w, h, text)
        split = doc_to_split[doc]
        gid = doc_to_group[doc]
        exp_tag = exposure_map.get(doc, {}).get("tag", "")
        sha_to_splits[expected_sha].add(split)

        enriched.append({
            "line_id": line_id,
            "document": doc,
            "page_id": r["page_id"].strip(),
            "group_id": gid,
            "archive_family": archive_family_of(doc),
            "split": split,
            "image_path": r["image_path"].strip(),
            "text": text,
            "width": w,
            "height": h,
            "width_at_96px": w96,
            "min_ctc_steps": min_ctc,
            "ctc_feasible_stride8": ctc_ok,
            "within_2560px_at_96px": w_ok,
            "crop_sha256": expected_sha,
            "previous_pilot_split": (r.get("previous_pilot_split") or "").strip(),
            "external_exposure": exp_tag,
            "verification_method": r["verification_method"].strip(),
        })

    # Verify zero cross-split SHA-256 overlap
    cross_sha = {sha: sorted(sp) for sha, sp in sha_to_splits.items() if len(sp) > 1}
    if cross_sha:
        raise ValueError(f"Duplicate crop SHA-256 across splits: {list(cross_sha.items())[:5]}")

    # Deterministic ordering inside splits
    enriched.sort(key=lambda x: (str(x["split"]), str(x["document"]), str(x["line_id"])))
    by_split = {
        "train": [r for r in enriched if r["split"] == "train"],
        "val": [r for r in enriched if r["split"] == "val"],
        "test": [r for r in enriched if r["split"] == "test"],
    }
    test_unexposed = [r for r in by_split["test"] if not r["external_exposure"]]
    pilot_test_23 = [r for r in by_split["test"] if r["previous_pilot_split"] == "test"]

    # Cross-split normalized text overlap audit (len >= 15)
    norm_to_splits: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in enriched:
        nt = normalize_for_overlap(str(r["text"]))
        if len(nt) >= 15:
            norm_to_splits[nt][str(r["split"])].append(str(r["line_id"]))
    cross_split_text = [
        {"normalized_text": nt, "by_split": dict(sp_map)}
        for nt, sp_map in norm_to_splits.items()
        if len(sp_map) > 1
    ]

    # Synth100k leakage & unified charset audit
    synth_vocab, synth_lines = load_synth_vocab_and_lines(synth_path)
    synth_exact = {t for _, t in synth_lines}
    synth_norm = {normalize_for_overlap(t) for _, t in synth_lines}
    synth_prefix24: dict[str, list[str]] = defaultdict(list)
    for sf, t in synth_lines:
        nt = normalize_for_overlap(t)
        if len(nt) >= 24:
            if len(synth_prefix24[nt[:24]]) < 3:
                synth_prefix24[nt[:24]].append(f"{sf}:{t[:40]}")

    synth_exact_hits = []
    synth_norm_hits = []
    synth_prefix_hits = []
    for r in enriched:
        t = str(r["text"])
        nt = normalize_for_overlap(t)
        if t in synth_exact:
            synth_exact_hits.append({"line_id": r["line_id"], "split": r["split"], "text": t})
        if len(nt) >= 8 and nt in synth_norm:
            synth_norm_hits.append({"line_id": r["line_id"], "split": r["split"], "text": t})
        if len(nt) >= 24 and nt[:24] in synth_prefix24:
            synth_prefix_hits.append({
                "line_id": r["line_id"],
                "split": r["split"],
                "text_prefix": t[:60],
                "synth_examples": synth_prefix24[nt[:24]],
            })

    # Charset audit per split & unified Stage 2 charset
    split_chars: dict[str, Counter[str]] = {sp: Counter() for sp in ("train", "val", "test")}
    all_real_chars: Counter[str] = Counter()
    for r in enriched:
        for ch in str(r["text"]):
            split_chars[str(r["split"])][ch] += 1
            all_real_chars[ch] += 1

    synth_vocab_set = set(synth_vocab)
    real_only_chars = sorted(ch for ch in all_real_chars if ch not in synth_vocab_set)
    unified_chars = list(synth_vocab) + real_only_chars if synth_vocab else sorted(all_real_chars)
    unified_vocab_payload = {
        "version": "stage2_unified_v1",
        "blank_token": "<BLANK>",
        "blank_id": 0,
        "synth100k_characters_count": len(synth_vocab),
        "real_only_characters_added": [
            {"char": ch, "codepoint": f"U+{ord(ch):04X}", "name": unicodedata.name(ch, "UNKNOWN"), "count": all_real_chars[ch]}
            for ch in real_only_chars
        ],
        "characters": unified_chars,
        "char_to_id": {ch: idx + 1 for idx, ch in enumerate(unified_chars)},
        "id_to_char": {"0": "<BLANK>", **{str(idx + 1): ch for idx, ch in enumerate(unified_chars)}},
        "num_characters": len(unified_chars),
        "num_classes": len(unified_chars) + 1,
    }

    unseen_in_train_val = sorted(set(split_chars["val"]) - set(split_chars["train"]))
    unseen_in_train_test = sorted(set(split_chars["test"]) - set(split_chars["train"]))
    unseen_in_train_and_synth_val = sorted(set(split_chars["val"]) - (set(split_chars["train"]) | synth_vocab_set))
    unseen_in_train_and_synth_test = sorted(set(split_chars["test"]) - (set(split_chars["train"]) | synth_vocab_set))

    # Build document_groups.csv rows
    by_doc_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in enriched:
        by_doc_rows[str(r["document"])].append(r)
    doc_group_rows: list[dict[str, object]] = []
    for doc in sorted(by_doc_rows):
        dl = by_doc_rows[doc]
        gid = doc_to_group[doc]
        pilots = sorted({str(x["previous_pilot_split"]) for x in dl if x["previous_pilot_split"]})
        doc_group_rows.append({
            "document": doc,
            "group_id": gid,
            "archive_family": archive_family_of(doc),
            "split": doc_to_split[doc],
            "line_count": len(dl),
            "pilot_splits": ",".join(pilots),
            "external_exposure": exposure_map.get(doc, {}).get("tag", ""),
            "group_rationale": group_rationale[gid],
        })

    # Write outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "split_manifest.csv", SPLIT_COLUMNS, enriched)
    write_csv(out_dir / "train.csv", SPLIT_COLUMNS, by_split["train"])
    write_csv(out_dir / "val.csv", SPLIT_COLUMNS, by_split["val"])
    write_csv(out_dir / "test.csv", SPLIT_COLUMNS, by_split["test"])
    write_csv(out_dir / "test_unexposed.csv", SPLIT_COLUMNS, test_unexposed)
    write_csv(out_dir / "pilot_test_23.csv", SPLIT_COLUMNS, pilot_test_23)
    write_csv(out_dir / "document_groups.csv", DOC_GROUP_COLUMNS, doc_group_rows)
    (out_dir / "charset_stage2_unified.json").write_text(
        json.dumps(unified_vocab_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Summarize per-split stats & diplomatic mark counts
    diplomatic_marks = ("।", "॥", "•", "∙", "्", "\u200c", "\u200d")
    split_summary = {}
    for name, subset in (
        ("train", by_split["train"]),
        ("val", by_split["val"]),
        ("test", by_split["test"]),
        ("test_unexposed", test_unexposed),
        ("pilot_test_23", pilot_test_23),
    ):
        split_summary[name] = {
            "lines": len(subset),
            "fraction_of_total": round(len(subset) / len(enriched), 4),
            "documents": len({r["document"] for r in subset}),
            "groups": len({r["group_id"] for r in subset}),
            "total_codepoints": sum(len(str(r["text"])) for r in subset),
            "by_archive_family": dict(sorted(Counter(str(r["archive_family"]) for r in subset).items())),
            "over_2560px_at_96px": sum(not bool(r["within_2560px_at_96px"]) for r in subset),
            "ctc_infeasible_stride8": sum(not bool(r["ctc_feasible_stride8"]) for r in subset),
            "diplomatic_mark_counts": {
                m: sum(str(r["text"]).count(m) for r in subset) for m in diplomatic_marks
            },
        }

    audit_report = {
        "split_version": config["split_version"],
        "source_manifest": str(manifest_csv.as_posix()),
        "source_manifest_sha256": sha256_file(manifest_path),
        "config_path": str(config_json.as_posix()),
        "config_sha256": sha256_file(config_path),
        "total_lines": len(enriched),
        "total_documents": len(documents),
        "total_groups": len(set(doc_to_group.values())),
        "non_nfc_lines": non_nfc_lines,
        "split_summary": split_summary,
        "invariants": {
            "group_disjoint_across_splits": True,
            "document_disjoint_across_splits": True,
            "crop_sha256_disjoint_across_splits": True,
            "pilot_split_leakage_free": True,
            "all_lines_stride8_ctc_feasible": all(bool(r["ctc_feasible_stride8"]) for r in enriched),
            "val_test_within_2560px_at_96px": all(
                bool(r["within_2560px_at_96px"]) for r in by_split["val"] + by_split["test"]
            ),
        },
        "leakage_audit": {
            "cross_split_identical_normalized_lines_ge15": cross_split_text,
            "synth100k_lines_checked": len(synth_lines),
            "synth100k_exact_matches": synth_exact_hits,
            "synth100k_normalized_ge8_matches": synth_norm_hits,
            "synth100k_prefix24_formula_matches": synth_prefix_hits,
            "documented_external_exposure": exposure_map,
        },
        "charset_audit": {
            "synth100k_vocab_size": len(synth_vocab),
            "real_unique_chars": len(all_real_chars),
            "unified_stage2_vocab_size": len(unified_chars),
            "real_only_chars_added": unified_vocab_payload["real_only_characters_added"],
            "val_chars_unseen_in_real_train": [
                {"char": ch, "codepoint": f"U+{ord(ch):04X}", "name": unicodedata.name(ch, "UNKNOWN")}
                for ch in unseen_in_train_val
            ],
            "test_chars_unseen_in_real_train": [
                {"char": ch, "codepoint": f"U+{ord(ch):04X}", "name": unicodedata.name(ch, "UNKNOWN")}
                for ch in unseen_in_train_test
            ],
            "val_chars_unseen_in_train_or_synth": unseen_in_train_and_synth_val,
            "test_chars_unseen_in_train_or_synth": unseen_in_train_and_synth_test,
        },
        "output_fingerprints": {
            name: sha256_file(out_dir / name)
            for name in (
                "split_manifest.csv",
                "train.csv",
                "val.csv",
                "test.csv",
                "test_unexposed.csv",
                "pilot_test_23.csv",
                "document_groups.csv",
                "charset_stage2_unified.json",
            )
        },
    }

    (out_dir / "audit_report.json").write_text(
        json.dumps(audit_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return audit_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--synth-dir", type=Path, default=DEFAULT_SYNTH_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-image-hash", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_research_splits(
        manifest_csv=args.manifest,
        config_json=args.config,
        output_dir=args.output_dir,
        synth_dir=args.synth_dir,
        verify_images=not args.skip_image_hash,
    )
    print(f"Built {report['split_version']}: {report['total_lines']} lines / {report['total_documents']} docs / {report['total_groups']} groups")
    for name, st in report["split_summary"].items():
        print(f"  {name:15s}: {st['lines']:4d} lines ({st['fraction_of_total']*100:5.1f}%) | {st['documents']:2d} docs | {st['groups']:2d} groups | >2560px={st['over_2560px_at_96px']} | ctc_fail={st['ctc_infeasible_stride8']}")
    print("Invariants:", report["invariants"])
    print("Cross-split identical lines (>=15):", len(report["leakage_audit"]["cross_split_identical_normalized_lines_ge15"]))
    print("Val chars unseen in real train:", report["charset_audit"]["val_chars_unseen_in_real_train"])
    print("Test chars unseen in real train:", report["charset_audit"]["test_chars_unseen_in_real_train"])
    print("Val/Test chars unseen in train+synth:", report["charset_audit"]["val_chars_unseen_in_train_or_synth"], report["charset_audit"]["test_chars_unseen_in_train_or_synth"])


if __name__ == "__main__":
    main()
