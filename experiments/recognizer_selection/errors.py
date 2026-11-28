"""Count edits and measure exact retention of reference marks under one optimal alignment."""

import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata

from rapidfuzz.distance import Levenshtein

from recognize import EXPERIMENT, MANIFESTS
from score import read_manifest


MARKS = {'aa': 'ा', 'short_i': 'ि', 'long_i': 'ी', 'virama': '्', 'danda': '।॥'}


def mark_classes(char):
    groups = [key for key, chars in MARKS.items() if char in chars]
    if 'DEVANAGARI VOWEL SIGN' in unicodedata.name(char, ''):
        groups.append('all_devanagari_vowel_signs')
    return groups


def measure(model):
    result = {}
    for split in ('val', 'test'):
        run = EXPERIMENT / model / split / 'predictions.jsonl'
        pred_rows = [json.loads(line) for line in run.read_text(encoding='utf-8').split('\n') if line]
        preds = {row['line_id']: row['prediction'] for row in pred_rows}
        refs = read_manifest(MANIFESTS[split])
        if len(refs) != len(pred_rows) or preds.keys() != {row['line_id'] for row in refs}:
            raise ValueError('The line IDs do not match the reference manifest')
        counts = Counter()
        occurrences, lost = Counter(), Counter()
        for row in refs:
            ref, pred = row['text'], preds[row['line_id']]
            for char in ref:
                occurrences.update(mark_classes(char))
            for op in Levenshtein.editops(ref, pred):
                if op.tag != 'insert':
                    lost.update(mark_classes(ref[op.src_pos]))
                changed = (ref[op.src_pos] if op.tag != 'insert' else '') + (pred[op.dest_pos] if op.tag != 'delete' else '')
                counts[op.tag] += 1
                counts['total_edits'] += 1
                counts['touches_devanagari_vowel_sign'] += any('DEVANAGARI VOWEL SIGN' in unicodedata.name(c, '') for c in changed)
                counts['touches_virama'] += '\u094d' in changed
                counts['touches_punctuation'] += any(unicodedata.category(c).startswith('P') for c in changed)
                counts['touches_space_or_format'] += any(c.isspace() or unicodedata.category(c) == 'Cf' for c in changed)
        result[split] = dict(counts)
        result[split]['reference_mark_retention'] = {
            group: {'matched': total - lost[group], 'reference': total} for group, total in occurrences.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='+')
    parser.add_argument('--output', type=Path, help='Write a combined table for all requested models')
    args = parser.parse_args()
    results = {model: measure(model) for model in args.models}
    if args.output:
        args.output.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    else:
        for model, result in results.items():
            (EXPERIMENT / f'{model}_errors.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
