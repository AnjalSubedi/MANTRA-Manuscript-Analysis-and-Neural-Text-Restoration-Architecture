"""Calculate paired line outcomes and a reference-only two-system selection ceiling."""

import argparse
import json

from recognize import EXPERIMENT, MANIFESTS
from score import edit_distance, read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('primary')
    parser.add_argument('comparison')
    parser.add_argument('--splits', nargs='+', choices=MANIFESTS, default=['val', 'test'])
    args = parser.parse_args()
    results = {}
    for split in args.splits:
        rows = read_manifest(MANIFESTS[split])
        predictions = []
        for model in [args.primary, args.comparison]:
            path = EXPERIMENT / model / split / 'predictions.jsonl'
            raw = [json.loads(line) for line in path.read_text(encoding='utf-8').split('\n') if line]
            outputs = {r['line_id']: r['prediction'] for r in raw}
            if len(raw) != len(rows) or outputs.keys() != {r['line_id'] for r in rows}:
                raise ValueError(f'Unpaired predictions in {path}')
            predictions.append(outputs)
        groups = {'all': rows}
        if split == 'test':
            groups['without_royal_grant'] = [r for r in rows if r['document'] != 'LD_0001_0001']
        results[split] = {}
        for group, lines in groups.items():
            edits = [(edit_distance(predictions[0][r['line_id']], r['text']),
                      edit_distance(predictions[1][r['line_id']], r['text'])) for r in lines]
            chars = sum(len(r['text']) for r in lines)
            results[split][group] = {'lines': len(lines), 'reference_characters': chars,
                'primary_wins': sum(a < b for a,b in edits), 'comparison_wins': sum(b < a for a,b in edits),
                'ties': sum(a == b for a,b in edits), 'primary_cer': sum(a for a,_ in edits) / chars,
                'comparison_cer': sum(b for _,b in edits) / chars,
                'whole_line_oracle_cer': sum(min(pair) for pair in edits) / chars}
    output = EXPERIMENT / f'{args.primary}_vs_{args.comparison}.json'
    output.write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
