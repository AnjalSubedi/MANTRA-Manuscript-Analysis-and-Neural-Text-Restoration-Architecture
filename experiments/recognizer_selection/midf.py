"""Line-only inference with the MIDF checkpoint and Kraken 7.1.1's published network."""

import importlib.util
import json
import sys

import numpy as np
from PIL import Image, ImageOps
from safetensors import safe_open
import torch


def load_network(directory, threads):
    # The wheel's network module and its three PyTorch-only siblings suffice for
    # pre-cropped lines on Windows. Kraken's training and layout stack is optional.
    source = directory.parents[1] / 'packages/kraken_source/kraken/lib/ppocr'
    spec = importlib.util.spec_from_file_location('midf_kraken_network', source / 'network.py',
                                                  submodule_search_locations=[str(source)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    torch.set_num_threads(threads)
    with safe_open(directory / 'model.safetensors', framework='pt') as weights:
        (identifier, meta), = json.loads(weights.metadata()['kraken_meta']).items()
        model = module.build_recognizer(meta['variant'], meta['num_classes'])
        prefix = identifier + '.nn.'
        model.load_state_dict({key.removeprefix(prefix): weights.get_tensor(key) for key in weights.keys()}, strict=True)
    codec = meta['codec']
    if any(len(ids) != 1 for ids in codec.values()) or len(codec) + 1 != meta['num_classes']:
        raise ValueError('This adapter expects one label per Kraken codec entry and a CTC blank')
    return model.eval(), identifier, meta


def line_tensor(path, height):
    # Kraken ImageInputTransforms for an RGB, fixed-height, variable-width line.
    with Image.open(path) as image:
        size = (int(image.width * height / image.height), height)
        rgb = image.convert('RGB').resize(size, Image.Resampling.LANCZOS)
    padded = ImageOps.expand(rgb, (16, 0, 16, 0), fill='white')
    pixels = torch.from_numpy(np.array(padded)).permute(2, 0, 1).float().div(255)
    return (pixels.max() - pixels).unsqueeze(0)


def load(directory, threads):
    model, _, meta = load_network(directory, threads)
    by_id = {ids[0]: char for char, ids in meta['codec'].items()}

    @torch.inference_mode()
    def predict(path):
        batch = line_tensor(path, meta['height'])
        logits, lengths = model(batch, torch.tensor([batch.shape[-1]]))
        ids = logits[0, :, 0, :lengths[0]].argmax(0).unique_consecutive().tolist()
        return ''.join(by_id[i] for i in ids if i), {}

    return predict
