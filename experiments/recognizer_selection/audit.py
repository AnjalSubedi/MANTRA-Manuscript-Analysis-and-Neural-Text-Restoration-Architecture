"""Audit manuscript grouping, crop identity, and possible matches to released references."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image

from recognize import EXPERIMENT, MANIFESTS, PILOT, ROOT
from score import compact, edit_distance, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXPERIMENT / 'audit.json')
    args = parser.parse_args()
    release = EXPERIMENT / 'publication_audit/predictions_large.csv'
    with release.open(encoding='utf-8-sig', newline='') as stream:
        public_rows = list(csv.DictReader(stream))
    references = [compact(row['ground_truth']) for row in public_rows]
    seen_crops, docs = set(), set()
    totals = {}
    for split, manifest in {'train': PILOT / 'train.csv', **MANIFESTS}.items():
        rows = read_manifest(manifest)
        documents = {r.get('document', 'FLAME') for r in rows}
        if docs & documents:
            raise ValueError(f'Split manuscript in {split}')
        docs.update(documents)
        exact, near = [], []
        for row in rows:
            with Image.open(ROOT / row['image_path']) as im:
                if im.size != (int(row['width']), int(row['height'])):
                    raise ValueError(f"Size mismatch {row['line_id']}")
                digest = hashlib.sha256(im.convert('RGB').tobytes()).digest()
            if digest in seen_crops:
                raise ValueError(f"Duplicate line pixels {row['line_id']}")
            seen_crops.add(digest)
            ref = compact(row['text'])
            if ref in references:
                exact.append(row['line_id'])
            elif len(ref) >= 20:
                # For a match of >=85% similarity, length alone bounds edit distance.
                matches = []
                for index, candidate in enumerate(references, 1):
                    length = max(len(ref), len(candidate))
                    if len(candidate) >= 20 and abs(len(ref) - len(candidate)) <= 0.15 * length:
                        distance = edit_distance(ref, candidate)
                        if distance <= 0.15 * length:
                            matches.append((1 - distance / length, index, distance, length))
                if matches:
                    similarity, index, distance, length = max(matches)
                    near.append({'line_id': row['line_id'], 'public_row_one_based': index,
                                 'edits': distance, 'max_length': length, 'similarity': similarity})
        totals[split] = {'lines': len(rows), 'reference_characters': sum(len(r['text']) for r in rows),
                         'documents': sorted(documents), 'exact_released_reference_matches': exact,
                         'near_released_reference_matches': near, 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}
    results = {'splits': totals, 'unique_rgb_crops': len(seen_crops), 'public_reference_rows': len(references),
               'public_csv_raw_edits': sum(edit_distance(row['ground_truth'], row['prediction']) for row in public_rows),
               'public_csv_raw_ref_chars': sum(len(row['ground_truth']) for row in public_rows),
               'public_reference_file_sha256': hashlib.sha256(release.read_bytes()).hexdigest(),
               'paper_figure_1_document': 'LD_0001_0001',
               'scope': 'Only the publicly released evaluation references can be searched. Training membership is unknown.'}
    args.output.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({s: [len(d['exact_released_reference_matches']),len(d['near_released_reference_matches'])]
                      for s,d in totals.items()}))


if __name__ == '__main__':
    main()
