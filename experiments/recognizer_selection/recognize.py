"""Run a released line recognizer on MANTRA crops, without sending images off-device."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / 'outputs/crnn_ctc/phase7_manuscript_finetune'
EXPERIMENT = ROOT / 'outputs/recognizer_selection'
MANIFESTS = {
    'val': PILOT / 'val.csv',
    'test': PILOT / 'test.csv',
    'sanskrit': ROOT / 'outputs/crnn_ctc/phase6_inputs_2026-11-27/flame_sanskrit.csv',
}


def old_nepali(directory, threads, nbest=1):
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, PreTrainedTokenizerFast, VisionEncoderDecoderModel

    torch.set_num_threads(threads)
    processor = AutoImageProcessor.from_pretrained(directory, use_fast=False, local_files_only=True)
    tokenizer = PreTrainedTokenizerFast.from_pretrained(directory, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(directory, local_files_only=True).eval()
    config = model.generation_config
    if (config.num_beams, config.max_length, config.eos_token_id) != (5, 256, tokenizer.eos_token_id):
        raise ValueError('Expected the released five-beam Old Nepali generation configuration')
    config.num_return_sequences = nbest

    @torch.inference_mode()
    def predict(path):
        with Image.open(path) as image:
            pixels = processor(images=image.convert('RGB'), return_tensors='pt').pixel_values
        sequences = model.generate(pixels, generation_config=config)
        texts = tokenizer.batch_decode(sequences, skip_special_tokens=True)
        info = {'generated_tokens': int((sequences[0] != config.pad_token_id).sum()) - 1}
        if nbest > 1:
            info['candidates'] = texts
        return texts[0], info

    return predict


def paddle_dev(directory, threads):
    import cv2
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(directory / 'model.onnx'), options, providers=['CPUExecutionProvider'])
    keys = [''] + (directory / 'dict.txt').read_text(encoding='utf-8').splitlines() + [' ']
    input_name = session.get_inputs()[0].name
    height = session.get_inputs()[0].shape[2]

    def predict(path):
        # PaddleOCR RecResizeImg, with a batch of one and a 320-pixel minimum canvas.
        with Image.open(path) as image:
            bgr = cv2.cvtColor(np.array(image.convert('RGB')), cv2.COLOR_RGB2BGR)
        width = int(np.ceil(height * bgr.shape[1] / bgr.shape[0]))
        canvas_width = max(320, int(height * (bgr.shape[1] / bgr.shape[0])))
        resized = cv2.resize(bgr, (min(width, canvas_width), height), interpolation=cv2.INTER_LINEAR)
        pixels = np.zeros((1, 3, height, canvas_width), dtype=np.float32)
        pixels[0, :, :, :resized.shape[1]] = resized.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1
        probs = session.run(None, {input_name: pixels})[0][0]
        if probs.shape[1] != len(keys):
            raise ValueError(f'Model has {probs.shape[1]} classes, dictionary has {len(keys)}')
        ids = probs.argmax(axis=1)
        keep = np.concatenate(([True], ids[1:] != ids[:-1])) & (ids != 0)
        return ''.join(keys[i] for i in ids[keep]), {}

    return predict


def tesseract(directory, threads):
    import os
    os.environ['OMP_THREAD_LIMIT'] = str(threads)
    from PIL import Image
    from tesserocr import OEM, PSM, PyTessBaseAPI

    api = PyTessBaseAPI(path=str(directory), lang='nep', psm=PSM.SINGLE_LINE, oem=OEM.LSTM_ONLY)

    def predict(path):
        with Image.open(path) as image:
            api.SetImage(image.convert('RGB'))
            api.SetSourceResolution(300)
            # The text API appends a line-record delimiter.
            text = api.GetUTF8Text().removesuffix('\n').removesuffix('\r')
        api.Clear()
        return text, {}

    return predict


def flame(directory, threads):
    import sys
    import torch
    from PIL import Image

    sys.path.insert(0, str(EXPERIMENT / 'packages/flame'))
    from ocr_defaults import AlignCollate, load_inference_model

    torch.set_num_threads(threads)
    model, converter, opt, _ = load_inference_model(directory / 'vadakautuhala.pth', device=torch.device('cpu'))
    collate = AlignCollate(imgH=opt.imgH, imgW=opt.imgW, keep_ratio_with_pad=opt.PAD,
                           width_policy=opt.width_policy)
    placeholder = torch.zeros((1, opt.batch_max_length + 1), dtype=torch.long)

    @torch.inference_mode()
    def predict(path):
        with Image.open(path) as image:
            batch, _ = collate([(image.convert('L'), str(path))])
        logits = model(batch, placeholder, is_train=False)
        text, = converter.decode(logits.argmax(2), torch.IntTensor([logits.size(1)]))
        return text, {}

    return predict


def sano(directory, threads):
    import cv2
    import numpy as np
    import onnxruntime as ort

    meta = json.loads((directory / 'meta.json').read_text(encoding='utf-8'))
    if meta['norm']:
        raise ValueError('This release expects simple grayscale inversion')
    height = meta['H']
    alphabet = [''] + meta['chars']
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    reader = ort.InferenceSession(str(directory / 'rec_fp32.onnx'), options, providers=['CPUExecutionProvider'])
    input_name = reader.get_inputs()[0].name
    if reader.get_outputs()[0].shape[-1] != len(alphabet):
        raise ValueError('The sanoOCR weights and character list disagree')

    def predict(path):
        gray = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f'Could not decode {path}')
        source_height, source_width = gray.shape
        width = max(8, min(4096, round(source_width * height / source_height)))
        method = cv2.INTER_AREA if source_height > height else cv2.INTER_LINEAR
        pixels = cv2.resize(gray, (width, height), interpolation=method).astype(np.float32)
        logits = reader.run(None, {input_name: (1 - pixels / 255)[None, None, :, :]})[0]
        ids = logits[0].argmax(axis=1)
        keep = np.concatenate(([True], ids[1:] != ids[:-1])) & (ids != 0)
        return ''.join(alphabet[i] for i in ids[keep]), {}

    return predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=['old_base', 'old_nepali', 'heidelberg', 'paddle_dev', 'midf', 'midf_head', 'flame', 'htrvt', 'paddle_vl', 'tesseract', 'sano'])
    parser.add_argument('--splits', nargs='+', choices=MANIFESTS, default=['val', 'test'])
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--model-dir', type=Path)
    args = parser.parse_args()
    directory = args.model_dir or EXPERIMENT / 'models' / args.model
    if args.model == 'htrvt':
        from htrvt import load as factory
    elif args.model in ('midf', 'midf_head'):
        from midf import load as factory
    elif args.model == 'paddle_vl':
        from paddle_vl import load as factory
    elif args.model == 'paddle_dev':
        factory = paddle_dev
    elif args.model == 'tesseract':
        factory = tesseract
    elif args.model == 'flame':
        factory = flame
    elif args.model == 'sano':
        factory = sano
    else:
        factory = old_nepali
    # Keep five candidates on the Base and demo releases for the correction diagnostic.
    if args.model in ('old_base', 'heidelberg'):
        predict = factory(directory, args.threads, nbest=5)
    else:
        predict = factory(directory, args.threads)

    for split in args.splits:
        manifest = MANIFESTS[split]
        with manifest.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        out = EXPERIMENT / args.model / split
        out.mkdir(parents=True, exist_ok=True)
        final_path = out / 'predictions.jsonl'
        if final_path.exists():
            raise FileExistsError(final_path)
        temporary = out / 'predictions.jsonl.part'
        started = time.monotonic()
        with temporary.open('w', encoding='utf-8') as writer:
            for index, row in enumerate(rows, 1):
                # Never pass the reference transcript, document ID, or split to the recognizer.
                prediction, info = predict(ROOT / row['image_path'])
                record = {'line_id': row['line_id'], 'prediction': prediction, **info}
                writer.write(json.dumps(record, ensure_ascii=False) + '\n')
                writer.flush()
                if index == 1 or index % 5 == 0 or index == len(rows):
                    print(f'{args.model} {split} {index}/{len(rows)} ({time.monotonic()-started:.1f}s)', flush=True)
        temporary.replace(final_path)
        metadata = {'lines': len(rows), 'seconds': round(time.monotonic()-started, 3), 'device': 'cpu',
                    'threads': args.threads, 'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest()}
        (out / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
