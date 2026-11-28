"""Score complete, ID-matched predictions using MANTRA's diplomatic code-point CER."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import unicodedata

from recognize import EXPERIMENT, MANIFESTS, ROOT

sys.path.insert(0, str(ROOT / 'src'))
from stage2_htr.metrics import edit_distance


def compact(text):
    return ''.join(c for c in unicodedata.normalize('NFC', text) if not c.isspace() and unicodedata.category(c) != 'Cf')


def metrics(rows):
    ref_chars = sum(len(row['ref']) for row in rows)
    edits = sum(row['edits'] for row in rows)
    compact_length = sum(len(compact(row['ref'])) for row in rows)
    out = {'lines': len(rows), 'edits': edits, 'reference_characters': ref_chars, 'cer': edits / ref_chars,
           'exact_lines': sum(row['edits'] == 0 for row in rows),
           'blank_lines': sum(row['pred'] == '' for row in rows),
           'compact_cer': sum(edit_distance(compact(row['ref']), compact(row['pred'])) for row in rows) / compact_length}
    if all('oracle_edits' in row for row in rows):
        out['five_candidate_oracle_cer'] = sum(row['oracle_edits'] for row in rows) / ref_chars
        out['lines_oracle_improves'] = sum(row['oracle_edits'] < row['edits'] for row in rows)
        out['five_candidate_exact_lines'] = sum(row['oracle_edits'] == 0 for row in rows)
    if all('finish_reason' in row for row in rows):
        out['generation_limit_stops'] = sum(row['finish_reason'] == 'length' for row in rows)
    if all('generated_tokens' in row for row in rows):
        out['max_generated_tokens'] = max(row['generated_tokens'] for row in rows)
    return out


def read_manifest(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(not row['text'].strip() for row in rows) or len({row['line_id'] for row in rows}) != len(rows):
        raise ValueError(f'Empty references or nonunique IDs in {path}')
    return rows


def score_split(model, split, rows):
    directory = EXPERIMENT / model / split
    run_path = directory / ('metrics.json' if model == 'crnn' else 'run.json')
    run = json.loads(run_path.read_text(encoding='utf-8'))
    if run['manifest_sha256'] != hashlib.sha256(MANIFESTS[split].read_bytes()).hexdigest():
        raise ValueError(f'{model} used a different {split} manifest')
    raw = [json.loads(line) for line in (directory / 'predictions.jsonl').read_text(encoding='utf-8').split('\n') if line]
    outputs = {p['line_id']: p for p in raw}
    if len(raw) != len(rows) or outputs.keys() != {r['line_id'] for r in rows}:
        raise ValueError(f'Missing, duplicate or foreign predictions for {model}/{split}')
    records = []
    for row in rows:
        output = outputs[row['line_id']]
        pred, ref = output['prediction'], row['text']
        record = {'line_id': row['line_id'], 'document': row.get('document', 'FLAME'),
                  'ref': ref, 'pred': pred, 'edits': edit_distance(pred, ref)}
        record.update({key: output[key] for key in ('generated_tokens', 'finish_reason') if key in output})
        if 'candidates' in output:
            if len(output['candidates']) != 5 or output['candidates'][0] != pred:
                raise ValueError('Expected ordered top-five candidates with the prediction first')
            record['oracle_edits'] = min(edit_distance(alt, ref) for alt in output['candidates'])
        records.append(record)
    by_doc = {doc: metrics([r for r in records if r['document'] == doc]) for doc in sorted({r['document'] for r in records})}
    result = {'all': metrics(records), 'documents': by_doc,
              'macro_document_cer': sum(doc['cer'] for doc in by_doc.values()) / len(by_doc), 'seconds': run['seconds']}
    if split == 'test':
        result['without_royal_grant'] = metrics([r for r in records if r['document'] != 'LD_0001_0001'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('models', nargs='+')
    parser.add_argument('--splits', nargs='+', choices=MANIFESTS, default=list(MANIFESTS))
    parser.add_argument('--output', type=Path, default=EXPERIMENT / 'metrics.json')
    args = parser.parse_args()
    results = {m: {} for m in args.models}
    for split in args.splits:
        rows = read_manifest(MANIFESTS[split])
        for model in args.models:
            result = results[model][split] = score_split(model, split, rows)
            print(f"{model:12} {split:9} {result['all']['cer']:.2%} ({result['all']['edits']} edits)")
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
