"""Check review prioritization and a reference-blind CTC reranker on five TrOCR readings."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from rapidfuzz.distance import Levenshtein
import torch
from torch.nn import functional as F

from midf import line_tensor, load_network
from recognize import EXPERIMENT, MANIFESTS, ROOT
from score import read_manifest


def candidate_scores(log_probs, candidates, codec):
    """Sum all legal CTC alignments of each whole candidate against the crop."""
    scores = {}
    for text in dict.fromkeys(candidates):
        if any(char not in codec for char in text):
            continue
        labels = [codec[char][0] for char in text]
        needed = len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))
        if needed > log_probs.size(0):
            continue
        loss = F.ctc_loss(log_probs, torch.tensor(labels, dtype=torch.long),
                          (log_probs.size(0),), (len(labels),), blank=0, reduction='sum')
        if torch.isfinite(loss):
            scores[text] = -loss.item()
    return scores


def matched_positions(reference, transcription):
    positions = set()
    for tag, start, end, _, _ in Levenshtein.opcodes(reference, transcription):
        if tag == 'equal':
            positions.update(range(start, end))
    return positions


def review_budget(rows, priority):
    count = math.ceil(len(rows) / 4)
    ranked = sorted(rows, key=lambda row: (-row[priority], row['id']))
    reviewed, remaining = ranked[:count], ranked[count:]
    errors = sum(r['raw_edits'] for r in rows)
    flagged = sum(r['raw_edits'] for r in reviewed)
    remaining_chars = sum(r['chars'] for r in remaining)
    return {'reviewed_lines': count, 'edits_on_reviewed_lines': flagged,
            'fraction_of_raw_edits_flagged': flagged / errors if errors else None,
            'reference_characters_on_reviewed_lines': sum(r['chars'] for r in reviewed),
            'retained_cer': (errors - flagged) / remaining_chars if remaining_chars else None}


def summarize(rows):
    chars = sum(r['chars'] for r in rows)
    raw = sum(r['raw_edits'] for r in rows)
    reranked = sum(r['reranked_edits'] for r in rows)
    oracle = sum(r['oracle_edits'] for r in rows)
    changes = [r for r in rows if r['changed']]
    return {'lines': len(rows), 'reference_characters': chars, 'raw_edits': raw,
            'reranked_edits': reranked, 'reranked_cer': reranked / chars,
            'oracle_edits': oracle, 'oracle_cer': oracle / chars,
            'compatible_top1_lines': sum(r['top1_supported'] for r in rows),
            'eligible_lines': sum(r['eligible'] for r in rows),
            'unique_candidates': sum(r['unique'] for r in rows),
            'compatible_unique_candidates': sum(r['supported'] for r in rows),
            'changed_lines': len(changes),
            'changed_helped': sum(r['reranked_edits'] < r['raw_edits'] for r in changes),
            'changed_harmed': sum(r['reranked_edits'] > r['raw_edits'] for r in changes),
            'changed_tied': sum(r['reranked_edits'] == r['raw_edits'] for r in changes),
            'previously_matching_reference_positions_lost': sum(r['lost'] for r in changes),
            'new_matching_reference_positions_gained': sum(r['gained'] for r in changes),
            'review_by_disagreement': review_budget(rows, 'disagreement'),
            'review_by_cross_model_disagreement': review_budget(rows, 'cross_model_disagreement'),
            'review_by_predicted_length': review_budget(rows, 'length')}


@torch.inference_mode()
def probe(model_name, split, verifier, meta):
    manifest = MANIFESTS[split]
    rows = read_manifest(manifest)
    directory = EXPERIMENT / model_name / split
    run = json.loads((directory / 'run.json').read_text(encoding='utf-8'))
    if run['manifest_sha256'] != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError(f'Manifest mismatch for {model_name}/{split}')
    predictions = [json.loads(line) for line in (directory / 'predictions.jsonl').read_text(encoding='utf-8').split('\n') if line]
    by_id = {r['line_id']: r for r in predictions}
    if len(predictions) != len(rows) or by_id.keys() != {r['line_id'] for r in rows}:
        raise ValueError(f'Prediction IDs differ from {manifest}')
    chars_by_id = {ids[0]: char for char, ids in meta['codec'].items()}
    evaluated = []
    for row in rows:
        output = by_id[row['line_id']]
        raw, candidates = output['prediction'], output['candidates']
        if len(candidates) != 5 or candidates[0] != raw:
            raise ValueError('Expected five ordered readings, with top one first')
        batch = line_tensor(ROOT / row['image_path'], meta['height'])
        logits, lengths = verifier(batch, torch.tensor([batch.shape[-1]]))
        log_probs = logits[0, :, 0, :int(lengths[0])].T.log_softmax(-1).unsqueeze(1)
        scores = candidate_scores(log_probs, candidates, meta['codec'])
        eligible = raw in scores and len(scores) >= 2
        selected = max(scores, key=scores.get) if eligible else raw
        disagreement = sum(Levenshtein.normalized_distance(raw, alt) for alt in candidates[1:]) / 4
        greedy_ids = log_probs[:, 0].argmax(1).unique_consecutive().tolist()
        ctc_reading = ''.join(chars_by_id[index] for index in greedy_ids if index)
        # Restrict use of transcriptions to measuring decisions already made on the image and beams.
        ref = row['text']
        before = matched_positions(ref, raw)
        after = matched_positions(ref, selected)
        evaluated.append({'id': row['line_id'], 'document': row.get('document', 'FLAME'), 'chars': len(ref),
                          'raw_edits': Levenshtein.distance(ref, raw), 'reranked_edits': Levenshtein.distance(ref, selected),
                          'oracle_edits': min(Levenshtein.distance(ref, alt) for alt in candidates),
                          'changed': raw != selected, 'eligible': eligible, 'top1_supported': raw in scores,
                          'unique': len(set(candidates)), 'supported': len(scores), 'disagreement': disagreement,
                          'cross_model_disagreement': Levenshtein.normalized_distance(raw, ctc_reading),
                          'length': len(raw), 'lost': len(before - after), 'gained': len(after - before)})
    result = {'all': summarize(evaluated)}
    if split == 'test':
        result['without_royal_grant'] = summarize([r for r in evaluated if r['document'] != 'LD_0001_0001'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='+', choices=['heidelberg', 'old_base'])
    parser.add_argument('--splits', nargs='+', choices=MANIFESTS, default=['val', 'test', 'sanskrit'])
    parser.add_argument('--output', type=Path, default=EXPERIMENT / 'correction_diagnostics.json')
    args = parser.parse_args()
    verifier, _, meta = load_network(EXPERIMENT / 'models/midf_head', 1)
    if any(len(char) != 1 for char in meta['codec']):
        raise ValueError('Scoring Unicode strings directly requires one code point per CTC label')
    results = {}
    for model in args.models:
        results[model] = {}
        for split in args.splits:
            result = results[model][split] = probe(model, split, verifier, meta)
            counts = result['all']
            print(f"{model} {split}: {counts['raw_edits']} raw, {counts['reranked_edits']} reranked, "
                  f"{counts['oracle_edits']} oracle edits across {counts['lines']} lines", flush=True)
    args.output.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
