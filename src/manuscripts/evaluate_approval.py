"""Audit manuscript crops and publish a ledger of verified image–text pairs."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from PIL import Image, ImageChops


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/stage2_htr/manuscript_lines"
LIBRARY = ROOT / "Manuscript/Collection"
PILOT = ROOT / "outputs/crnn_ctc/phase7_manuscript_finetune"
NUMBERED = re.compile(r"^\s*(?:\[(\d+[^\]\s]*)\][ \t]+|(\d+[a-z]?)\t)(.+)$")
FOLIO = re.compile(r"^\[(\d+[rv][^\]]*)\]$")
EDITORIAL = re.compile(r"[\[\]⟦⟧⟨⟩⟪⟫…]|\.{3,}|[?]")
DIGITS = str.maketrans("0123456789", "०१२३४५६७८९")


@dataclass(frozen=True)
class EditionLine:
    file_row: int
    printed_number: str
    folio: str
    text: str
    contains_editorial_notation: bool


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fields):
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def edition_lines(path):
    """Use physical file rows so repeated edition numbers remain distinct."""
    folio = ""
    rows = []
    for row, source in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if match := FOLIO.fullmatch(source.strip()):
            folio = match[1]
            continue
        if not (match := NUMBERED.match(source)):
            continue
        raw = match[3]
        text = re.sub(r"[ \t]*¯[¯ \t]*", "", raw.replace("\u00ad", "")).strip()
        text = unicodedata.normalize("NFC", re.sub(r"\s+", " ", text))
        if any("\u0900" <= c <= "\u097f" for c in text):
            rows.append(EditionLine(row, match[1] or match[2], folio, text, bool(EDITORIAL.search(raw))))
    return rows


@lru_cache(maxsize=32768)
def comparison_text(text):
    text = unicodedata.normalize("NFC", text).translate(DIGITS)
    return "".join(c for c in text if "\u0900" <= c <= "\u097f")


def exact_text(text):
    return "".join(c for c in unicodedata.normalize("NFC", text)
                   if not c.isspace() and unicodedata.category(c) != "Cf")


def ordered_suggestions(crops, references, predictions):
    """Find a monotone candidate span within the edition, allowing missing lines."""
    if not crops or not references:
        return {}
    refs = [comparison_text(row.text) for row in references]
    similarities = []
    for crop in crops:
        texts = [comparison_text(text) for text in predictions.get(crop, {}).values()]
        rows = []
        for reference in refs:
            values = [SequenceMatcher(None, text, reference, autojunk=False).ratio()
                      for text in texts if text and reference]
            rows.append(0.72 * max(values) + 0.28 * sum(values) / len(values) if values else 0.0)
        similarities.append(rows)
    width = len(refs) + 1
    previous = [0.0] * width
    trace = [bytearray(width)]
    for i, ratios in enumerate(similarities, 1):
        current = [-0.19 * i] + [0.0] * (width - 1)
        direction = bytearray(width)
        for j, similarity in enumerate(ratios, 1):
            match = previous[j-1] + similarity - 0.46 if similarity >= 0.31 else float("-inf")
            skip_crop, skip_ref = previous[j] - 0.19, current[j-1] - 0.12
            current[j] = max(match, skip_crop, skip_ref)
            direction[j] = 1 if current[j] == match else 2 if current[j] == skip_crop else 3
        trace.append(direction)
        previous = current
    i, j = len(crops), max(range(width), key=previous.__getitem__)
    output = {}
    while i and j:
        action = trace[i][j]
        if action == 1:
            ref, similarities_here = references[j-1], similarities[i-1]
            margin = similarities_here[j-1] - max(similarities_here[:j-1]+similarities_here[j:], default=0.0)
            strings = [exact_text(text) for text in predictions.get(crops[i-1], {}).values()]
            exact = len(strings) >= 2 and all(text and text == exact_text(ref.text) for text in strings)
            output[crops[i-1]] = (ref, similarities_here[j-1], margin, exact)
        if action != 3:
            i -= 1
        if action != 2:
            j -= 1
    return output


def same_pixels(first, second):
    with Image.open(first) as a, Image.open(second) as b:
        return a.size == b.size and ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox() is None


def prior_references():
    by_document = defaultdict(list)
    for split in ("train", "val", "test"):
        path = PILOT / f"{split}.csv"
        for row_number, row in enumerate(read_csv(path), start=2):
            image = ROOT / row["image_path"]
            by_document[row["document"]].append((relative(path), row_number, row, image, digest(image)))
    return by_document


def prior_match(row, new_path, image_hash, candidates):
    # Require the same full crop. A shared page or a similar prediction is insufficient.
    matches = [(path, i, source) for path, i, source, image, sha in candidates
               if (source["width"], source["height"]) == (row["width"], row["height"])
               and (image_hash == sha or same_pixels(new_path, image))]
    if len(matches) > 1:
        raise ValueError(f"Several prior references match {row['line_id']}")
    return next(iter(matches), None)


def load_data(segmentation, evidence):
    pages = read_csv(segmentation / "pages.csv")
    lines = read_csv(segmentation / "lines.csv")
    indexed = {row["line_id"] for row in lines}
    if len(indexed) != len(lines):
        raise ValueError("Duplicate crop IDs")
    run = read_json(evidence / "ocr_run.json")
    if run["segmentation_index_sha256"] != digest(segmentation / "lines.csv"):
        raise ValueError("OCR suggestions were created from a different crop index")
    entries = [json.loads(row) for row in (evidence / "ocr_suggestions.jsonl").read_text(encoding="utf-8").splitlines()]
    ocr = {row["line_id"]: row["predictions"] for row in entries}
    if len(ocr) != len(entries) or indexed != ocr.keys():
        raise ValueError("OCR evidence is incomplete or contains different crop IDs")
    overlap = read_json(evidence / "overlap_matches.json")
    partners = defaultdict(set)
    for comparison in overlap["comparisons"]:
        for pair in comparison["line_pairs"]:
            a, b = pair["first"], pair["second"]
            if a not in indexed or b not in indexed:
                raise ValueError("Overlap evidence refers to a different crop set")
            partners[a].add(b)
            partners[b].add(a)
    return pages, lines, ocr, partners


def evaluate(segmentation, output):
    evidence = output / "evidence"
    pages, lines, ocr, partners = load_data(segmentation, evidence)
    previous = prior_references()
    manual_path = evidence / "visually_verified.json"
    manual = read_json(manual_path) if manual_path.exists() else {}
    holds_path = evidence / "visual_holds.json"
    holds = read_json(holds_path) if holds_path.exists() else {}
    indexed = {row["line_id"] for row in lines}
    if (manual.keys() | holds.keys()) - indexed:
        raise ValueError("Visual review includes an unknown crop ID")
    if manual.keys() & holds.keys():
        raise ValueError("A visually reviewed crop has conflicting decisions")
    collection = read_json(LIBRARY / "inventory.json")
    folders = {row["identifier"]: row["folder"] for row in collection["documents"]}
    output_rows, approved, duplicates = [], [], defaultdict(list)
    grouped = defaultdict(list)
    for row in lines:
        grouped[row["document_id"], row["page_id"]].append(row)
    editions = {}
    consumed_manual = set()
    used_edition_rows = set()
    model_agreements = []
    for page in pages:
        document, page_id = page["document_id"], page["page_id"]
        members = grouped[document, page_id]
        record_path = segmentation / page["page_record"]
        record = read_json(record_path)
        source = Path(page["source_scan"])
        if digest(source) != record["source_sha256"]:
            raise ValueError(f"Source scan changed: {source}")
        if document not in editions:
            edition = LIBRARY / folders[document] / "transcriptions" / f"{document}_transcription.txt"
            editions[document] = (edition, edition_lines(edition), digest(edition)) if edition.exists() else (edition, [], "")
        edition, references, edition_hash = editions[document]
        references_by_row = {ref.file_row: ref for ref in references}
        ids = [row["line_id"] for row in members]
        suggestions = ordered_suggestions(ids, references, ocr)
        for row, geometry in zip(members, record["lines"], strict=True):
            line_id = row["line_id"]
            if line_id != f'{document}__{geometry["line_id"]}':
                raise ValueError("Crop index order differs from saved page geometry")
            crop_path = segmentation / row["image_path"]
            image_hash = digest(crop_path)
            if image_hash != geometry["sha256"] or crop_path != record_path.parent / geometry["file"]:
                raise ValueError(f"Crop changed since segmentation: {line_id}")
            duplicates[image_hash].append(line_id)
            ink = max(geometry["boundary_ink_fraction_top_bottom"])
            suggestion = suggestions.get(line_id)
            item = {"line_id": line_id, "document": document, "page_id": page_id,
                    "image_path": relative(crop_path), "source_scan": relative(source),
                    "source_frame": row["source_frame"], "width": row["width"], "height": row["height"],
                    "crop_sha256": image_hash, "ink_contact_fraction": round(ink, 6),
                    "possible_overlap_with": " | ".join(sorted(partners[line_id])),
                    "page_preview": relative(segmentation / page["page_preview"]),
                    "crop_flags": row["flags"], "status": "needs_transcription_match", "reason": "No ranked edition line.",
                    "suggested_edition": relative(edition) if references else "", "suggested_edition_row": "",
                    "suggested_folio": "", "suggested_line_number": "", "suggested_text": "",
                    "comparison_similarity": "", "nearest_alternative_margin": ""}
            if suggestion:
                ref, score, margin, exact = suggestion
                item.update(suggested_edition_row=ref.file_row, suggested_folio=ref.folio,
                            suggested_line_number=ref.printed_number, suggested_text=ref.text,
                            comparison_similarity=round(score, 4), nearest_alternative_margin=round(margin, 4),
                            status="needs_alignment_review", reason="Ranked edition candidate awaits visual alignment.")
                if ref.contains_editorial_notation:
                    item["reason"] = "Proposed reference contains editorial notation or an uncertain reading."
                if exact and not ref.contains_editorial_notation and not partners[line_id]:
                    model_agreements.append(line_id)
            if partners[line_id]:
                item.update(status="needs_overlap_review", reason="Source geometry suggests repeated writing in another capture.")
            elif ink > 0.03:
                item.update(status="needs_boundary_review", reason="The crop has a high ink-contact flag.")
            benchmark = prior_match(row, crop_path, image_hash, previous[document])
            label = None
            if benchmark and not partners[line_id]:
                reference_path, reference_row, prior = benchmark
                label = (prior["text"], reference_path, reference_row, prior["split"], "verified_prior_crop")
            if line_id in manual:
                vote = manual[line_id]
                ref = references_by_row[vote["edition_row"]]
                if (vote["image_sha256"] != image_hash or vote["edition_sha256"] != edition_hash
                        or ref.contains_editorial_notation or partners[line_id] or benchmark):
                    raise ValueError(f"Visual decision conflicts with source evidence: {line_id}")
                identity = (edition, ref.file_row)
                if identity in used_edition_rows:
                    raise ValueError(f"Edition row was approved twice: {identity}")
                used_edition_rows.add(identity)
                consumed_manual.add(line_id)
                label = (ref.text, relative(edition), ref.file_row, "", "visual_edition_match")
            if line_id in holds:
                hold = holds[line_id]
                if hold["image_sha256"] != image_hash:
                    raise ValueError(f"Visual hold refers to a different crop: {line_id}")
                item.update(status="needs_manual_review", reason=hold["reason"])
                label = None
            if label:
                text, source_file, file_row, split, method = label
                if not text.strip():
                    raise ValueError(f"Approved line lacks a transcription: {line_id}")
                item.update(status="approved", reason=method)
                approved.append({field: item[field] for field in (
                    "line_id", "document", "page_id", "image_path", "width", "height", "source_scan", "source_frame", "crop_sha256"
                )} | {"text": text, "reference_path": source_file, "reference_row": file_row,
                      "previous_pilot_split": split, "verification_method": method})
            output_rows.append(item)
    if len(output_rows) != len(lines) or consumed_manual != set(manual):
        raise ValueError("Some crop IDs or reviewed rows were not evaluated")
    repeated = {key: ids for key, ids in duplicates.items() if len(ids) > 1}
    repeated_ids = {identifier for group in repeated.values() for identifier in group}
    for row in output_rows:
        if row["line_id"] in repeated_ids:
            row.update(status="needs_overlap_review", reason="Identical crop file occurs more than once.")
    approved = [row for row in approved if row["line_id"] not in repeated_ids]
    write_csv(output / "approval_ledger.csv", output_rows, list(output_rows[0]))
    write_csv(output / "approved_pairs.csv", approved, ["line_id", "document", "page_id", "image_path", "width", "height",
              "source_scan", "source_frame", "crop_sha256", "text", "reference_path", "reference_row",
              "previous_pilot_split", "verification_method"])
    write_json(evidence / "exact_copies.json", repeated)
    write_json(evidence / "exact_optical_agreement.json", model_agreements)
    report = {"crops_evaluated": len(lines), "source_scans_checked": len(pages), "approved_pairs": len(approved),
              "crops_with_ranked_reference": sum(bool(row["suggested_edition_row"]) for row in output_rows),
              "by_status": dict(Counter(row["status"] for row in output_rows)),
              "approved_by_evidence": dict(Counter(row["verification_method"] for row in approved)),
              "approved_by_existing_partition": dict(Counter(row["previous_pilot_split"] or "unassigned" for row in approved)),
              "approved_by_document": dict(Counter(row["document"] for row in approved)),
              "manual_layout_scans": sum(page["status"] == "review_only" for page in pages),
              "crop_files_in_exact_duplicate_groups": len(repeated_ids),
              "crops_with_possible_source_overlap": sum(bool(partner) for partner in partners.values())}
    write_json(output / "summary.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segmentation", type=Path, default=DATA / "segmentation_v4")
    parser.add_argument("--output-dir", type=Path, default=DATA / "approval_v1")
    args = parser.parse_args()
    evaluate(args.segmentation.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
