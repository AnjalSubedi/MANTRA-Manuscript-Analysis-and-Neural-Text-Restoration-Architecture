"""Segment the primary scans in a manuscript inventory and verify every crop."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image

if __package__:
    from .segment_lines import VERSION, atomic_json, discover_pages, run
else:
    from segment_lines import VERSION, atomic_json, discover_pages, run


ROOT = Path(__file__).resolve().parents[2]
PAGE_FIELDS = ("document_id", "page_id", "source_scan", "source_frame", "status", "review_status",
               "draft_lines", "page_record", "page_preview", "contact_sheet", "flags")
LINE_FIELDS = ("line_id", "document_id", "page_id", "region", "source_scan", "source_frame",
               "image_path", "width", "height", "review_status", "flags")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_index(path, fields, rows):
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def verify_crop(source, crop_path, line):
    """Rebuild the polygon mask independently and compare every exported pixel."""
    left, top, right, bottom = line["bbox_xyxy"]
    if not (0 <= left < right <= source.width and 0 <= top < bottom <= source.height):
        raise ValueError(f"Out-of-bounds crop: {crop_path.name}")
    polygon = np.asarray(line["polygon_xy"], dtype=np.int32)
    turning_points = np.flatnonzero(np.diff(polygon[:, 0]) <= 0)
    if not len(turning_points):
        raise ValueError(f"Missing bottom boundary: {crop_path.name}")
    split = int(turning_points[0]) + 1
    edges = polygon[:split], polygon[split:][::-1]
    columns = np.arange(left, right)
    boundaries = []
    for edge in edges:
        if (not len(edge) or edge[0, 0] != left or edge[-1, 0] != right - 1
                or np.any(np.diff(edge[:, 0]) <= 0)):
            raise ValueError(f"Malformed polygon: {crop_path.name}")
        boundaries.append(np.rint(np.interp(columns, edge[:, 0], edge[:, 1])).astype(int))
    upper, lower = boundaries
    if upper.min() != top or lower.max() != bottom or np.any(upper >= lower):
        raise ValueError(f"Geometry and bounding box disagree: {crop_path.name}")
    source_pixels = np.asarray(source.crop((left, top, right, bottom)))
    rows = np.arange(top, bottom)[:, None]
    mask = (rows >= upper) & (rows < lower)
    with Image.open(crop_path) as crop:
        pixels = np.asarray(crop)
    if (pixels.shape != source_pixels.shape or not np.array_equal(pixels[mask], source_pixels[mask])
            or np.any(pixels[~mask] != 255)):
        raise ValueError(f"Pixels do not match the source polygon: {crop_path.name}")
    return right - left, bottom - top


def index_document(job, output):
    identifier, source, scans, overrides = job
    destination = output / "manuscripts" / identifier
    run(argparse.Namespace(input_dir=source, output_dir=destination, pages=None, overrides=None), overrides)
    summary = read_json(destination / "summary.json")
    errors = {(row["source"], row["frame_index"]): row["error"] for row in summary["errors"]}
    page_rows, line_rows = [], []
    for scan in scans:
        page_path = destination / "pages" / scan.stem
        record_path = page_path / "page.json"
        source_path = str(scan.source)
        common = {"document_id": identifier, "page_id": scan.stem,
                  "source_scan": source_path, "source_frame": scan.frame_index + 1,
                  "review_status": "pending"}
        error = errors.get((source_path, scan.frame_index))
        if error:
            page_rows.append({**common, "status": "error", "draft_lines": 0, "flags": error})
            continue
        record = read_json(record_path)
        record_relative = record_path.relative_to(output).as_posix()
        page_flags = list(record["flags"])
        page_number = 0
        try:
            if (record["page_id"] != scan.stem or Path(record["source_file"]) != scan.source
                    or record["source_frame_index"] != scan.frame_index):
                raise ValueError("Page record does not match the scanned source")
            if record["lines"]:
                normalized = page_path / record["normalized_png"]
                with Image.open(normalized) as stream:
                    image = stream.convert("RGB")
                if list(image.size) != record["normalized_size"]:
                    raise ValueError("Normalized size does not match the page record")
                verified = []
                for line in record["lines"]:
                    crop = page_path / line["file"]
                    width, height = verify_crop(image, crop, line)
                    verified.append({**common, "region": line["region"],
                                     "line_id": f'{identifier}__{line["line_id"]}',
                                     "image_path": crop.relative_to(output).as_posix(),
                                     "width": width, "height": height, "flags": " | ".join(line["flags"])})
                line_rows.extend(verified)
                page_number = len(verified)
            status = record["status"]
        except (OSError, ValueError) as error:
            status = "error"
            page_flags.append(str(error))
        page_rows.append({**common, "status": status, "draft_lines": page_number,
                          "page_record": record_relative,
                          "page_preview": (page_path / "page_review.jpg").relative_to(output).as_posix(),
                          "contact_sheet": ((page_path / "line_contact_sheet.jpg").relative_to(output).as_posix()
                                            if page_number else ""), "flags": " | ".join(page_flags)})
    return page_rows, line_rows


def build_collection(args):
    collection, output = args.collection.resolve(), args.output_dir.resolve()
    if output == collection or collection in output.parents or output in collection.parents:
        raise ValueError("Choose an output folder separate from the manuscript originals")
    inventory = read_json(collection / "inventory.json")
    config = read_json(args.overrides) if args.overrides else {}
    defaults = {"archival_scan": True, "check_outer_edges": True, **config.get("defaults", {})}
    entries = [doc for doc in inventory["documents"] if doc["kind"] != "printed_edition_for_review"]
    if len({doc["identifier"] for doc in entries}) != len(entries):
        raise ValueError("Duplicate IDs in manuscript inventory")
    selected = set(args.documents or [doc["identifier"] for doc in entries])
    if missing := selected - {doc["identifier"] for doc in entries}:
        raise ValueError(f"Documents absent from manuscript inventory: {sorted(missing)}")
    jobs = []
    for entry in entries:
        identifier = entry["identifier"]
        if identifier not in selected:
            continue
        source = (collection / entry["folder"] / "scans").resolve()
        if not source.is_relative_to(collection) or not re.fullmatch(r"[A-Za-z0-9_-]+", identifier):
            raise ValueError(f"Invalid manuscript directory for {identifier}")
        scans = discover_pages(source)
        if len({scan.source for scan in scans}) != entry["scan_counts"]["manuscript_scan"]:
            raise ValueError(f"Primary scan inventory differs for {identifier}")
        overrides = {"defaults": defaults, **{scan.stem: config.get(scan.stem, {}) for scan in scans}}
        jobs.append((identifier, source, scans, overrides))
    if not jobs:
        raise ValueError("No manuscript scans selected")
    if not args.documents:
        present = {scan.stem for _, _, scans, _ in jobs for scan in scans}
        if unknown := config.keys() - present - {"defaults"}:
            raise ValueError(f"Overrides refer to unknown scan IDs: {sorted(unknown)}")
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".collection.lock"
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(descriptor)
    try:
        identity = {"source": str(collection), "version": VERSION, "documents": [job[0] for job in jobs]}
        identity_path = output / "collection_identity.json"
        if identity_path.exists() and read_json(identity_path) != identity:
            raise ValueError("This folder belongs to a different manuscript selection; choose a new output folder")
        atomic_json(identity_path, identity)
        cv2.setNumThreads(1)
        results = {}
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            work = {pool.submit(index_document, job, output): job[0] for job in jobs}
            for future in as_completed(work):
                identifier = work[future]
                try:
                    results[identifier] = future.result()
                except (OSError, ValueError) as error:
                    results[identifier] = ([{"document_id": identifier, "status": "error", "draft_lines": 0,
                                             "flags": str(error)}], [])
                print(f"Collection {len(results)}/{len(jobs)}: {identifier}, {len(results[identifier][1])} verified crops", flush=True)
        page_rows, line_rows = [], []
        for identifier, *_ in jobs:
            pages, lines = results[identifier]
            page_rows.extend(pages)
            line_rows.extend(lines)
        if len({row["line_id"] for row in line_rows}) != len(line_rows):
            raise ValueError("Duplicate line IDs in segmentation index")
        write_index(output / "pages.csv", PAGE_FIELDS, page_rows)
        write_index(output / "lines.csv", LINE_FIELDS, line_rows)
        counts = Counter(row["status"] for row in page_rows)
        summary = {"documents": len(jobs), "primary_pages": sum(len(job[2]) for job in jobs),
                   "page_status_counts": dict(counts), "lines_verified_pixel_for_pixel": len(line_rows),
                   "pages_with_flags": sum(bool(row["flags"]) for row in page_rows), "approved_lines": 0}
        atomic_json(output / "summary.json", summary)
        print(json.dumps(summary), flush=True)
        return 1 if counts["error"] else 0
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, default=ROOT / "Manuscript" / "Collection")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--overrides", type=Path, default=ROOT / "configs/manuscripts/collection.json")
    parser.add_argument("--documents", nargs="+", help="Catalogue IDs for a separate pilot run")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be at least one")
    try:
        return build_collection(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Collection segmentation failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
