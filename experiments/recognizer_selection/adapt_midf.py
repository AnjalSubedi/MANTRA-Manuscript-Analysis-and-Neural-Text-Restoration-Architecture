"""Adapt the released Sanskrit recognizer's linear CTC head on the 78 training lines."""

import json

from safetensors.torch import save_file
import torch

from midf import line_tensor, load_network
from fit_head import fit
from recognize import EXPERIMENT, PILOT, ROOT
from score import read_manifest


@torch.no_grad()
def features(model, meta, rows):
    features_per_line = []
    handle = model.head.fc.register_forward_pre_hook(lambda _mod, inputs: features_per_line.append(inputs[0].squeeze(0).clone()))
    try:
        for row in rows:
            pixels = line_tensor(ROOT / row['image_path'], meta['height'])
            model(pixels, torch.tensor([pixels.shape[-1]]))
    finally:
        handle.remove()
    return features_per_line


def main():
    torch.manual_seed(42)
    source = EXPERIMENT / 'models/midf'
    output = EXPERIMENT / 'models/midf_head'
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'training.json').exists():
        raise FileExistsError(output / 'training.json')
    model, identifier, meta = load_network(source, threads=1)
    train = read_manifest(PILOT / 'train.csv')
    val = read_manifest(PILOT / 'val.csv')
    if {r['document'] for r in train} & {r['document'] for r in val}:
        raise ValueError('A manuscript appears in training and validation')
    train_features = features(model, meta, train)
    val_features = features(model, meta, val)
    codec = meta['codec']
    additions = sorted(set(''.join(row['text'] for row in train)) - codec.keys())
    for char in additions:
        codec[char] = [len(codec) + 1]
    meta['num_classes'] = len(codec) + 1
    old = model.head.fc
    head = torch.nn.Linear(old.in_features, meta['num_classes'])
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(-10)
        head.weight[:old.out_features].copy_(old.weight)
        head.bias[:old.out_features].copy_(old.bias)
    model.head.fc = head
    by_id = {v[0]: k for k, v in codec.items()}
    targets = [torch.tensor([codec[ch][0] for ch in r['text']]) for r in train]
    report = fit(head, train_features, targets, val_features, val, by_id)
    report['added_training_characters'] = additions
    checkpoint = {identifier + '.nn.' + key: value.contiguous() for key, value in model.state_dict().items()}
    temp = output / 'model.safetensors.part'
    save_file(checkpoint, temp, metadata={'kraken_meta': json.dumps({identifier: meta})})
    temp.replace(output / 'model.safetensors')
    (output / 'training.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"Best validation CER {report['history'][report['best_epoch']]['validation_cer']:.2%} at epoch {report['best_epoch']}", flush=True)


if __name__ == '__main__':
    main()
