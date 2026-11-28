"""Transfer the published LAM HTR-VT encoder with a train-only Devanagari CTC head."""

import json
import sys

import numpy as np
from PIL import Image
from safetensors.torch import load_file, save_file
import torch

from recognize import EXPERIMENT, PILOT, ROOT


def backbone(directory, threads):
    sys.path.insert(0, str(EXPERIMENT / 'packages/htrvt'))
    from model import HTR_VT

    torch.set_num_threads(threads)
    checkpoint = torch.load(directory / 'LAM_10w.pth', map_location='cpu', weights_only=True, mmap=True)
    state = {k.removeprefix('module.'): v for k,v in checkpoint['state_dict_ema'].items()}
    model = HTR_VT.create_model(nb_cls=state['head.weight'].shape[0], img_size=[64, 512])
    model.load_state_dict(state, strict=True)
    return model.eval()


def pixels(path):
    with Image.open(path) as image:
        width = min(int(image.width * 64 / image.height), 512)
        line = np.array(image.convert('L').resize((width, 64)), dtype=np.float32) / 255
    return torch.from_numpy(np.pad(line, ((0, 0), (0, 512-width)), constant_values=1.0))[None, None]


def train():
    from fit_head import fit
    from score import read_manifest

    directory = EXPERIMENT / 'models/htrvt'
    if (directory / 'training.json').exists():
        raise FileExistsError(directory / 'training.json')
    torch.manual_seed(42)
    model = backbone(directory, threads=1)
    train_rows = read_manifest(PILOT / 'train.csv')
    val_rows = read_manifest(PILOT / 'val.csv')
    alphabet = sorted(set(''.join(row['text'] for row in train_rows)))
    by_id = dict(enumerate(alphabet, start=1))
    char_to_id = {char: i for i, char in by_id.items()}
    features = []
    hook = model.head.register_forward_pre_hook(lambda _mod, inputs: features.append(inputs[0].squeeze(0).detach().clone()))
    try:
        with torch.no_grad():
            for row in train_rows + val_rows:
                model(pixels(ROOT / row['image_path']))
    finally:
        hook.remove()
    targets = [torch.tensor([char_to_id[c] for c in row['text']]) for row in train_rows]
    head = torch.nn.Linear(model.head.in_features, 1 + len(alphabet))
    torch.nn.init.xavier_uniform_(head.weight)
    torch.nn.init.zeros_(head.bias)
    report = fit(head, features[:len(targets)], targets, features[len(targets):], val_rows, by_id, normalize_logits=True)
    report['alphabet'] = alphabet
    save_file(head.state_dict(), directory / 'head.safetensors')
    (directory / 'training.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f"HTR-VT best epoch {report['best_epoch']}, validation CER {report['history'][report['best_epoch']]['validation_cer']:.2%}", flush=True)


def load(directory, threads):
    model = backbone(directory, threads)
    alphabet = json.loads((directory / 'training.json').read_text(encoding='utf-8'))['alphabet']
    model.head = torch.nn.Linear(model.head.in_features, len(alphabet) + 1)
    model.head.load_state_dict(load_file(directory / 'head.safetensors'), strict=True)

    @torch.inference_mode()
    def predict(path):
        ids = model(pixels(path))[0].argmax(1).unique_consecutive().tolist()
        return ''.join(alphabet[i-1] for i in ids if i), {}

    return predict


if __name__ == '__main__':
    train()
