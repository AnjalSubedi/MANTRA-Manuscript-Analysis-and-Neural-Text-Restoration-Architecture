"""Fit a linear CTC output layer to frozen line features and select by validation edits."""

import random

import torch
from torch.nn.utils.rnn import pad_sequence

from score import edit_distance


def fit(head, train_features, targets, val_features, val, by_id, *, normalize_logits=False):
    seed, epochs, batch_size, learning_rate = 42, 24, 8, 0.001
    rng = random.Random(seed)
    for x, y in zip(train_features, targets, strict=True):
        if x.shape[0] < len(y) + (y[1:] == y[:-1]).sum().item():
            raise ValueError('Insufficient CTC frames for a training line')
    opt = torch.optim.AdamW(head.parameters(), lr=learning_rate, weight_decay=0.0001)
    criterion = torch.nn.CTCLoss(blank=0, reduction='mean')
    ref_chars = sum(len(r['text']) for r in val)
    history, best = [], {}
    best_edits, best_epoch = float('inf'), None
    for epoch in range(epochs + 1):
        if epoch:
            order = list(range(len(targets)))
            rng.shuffle(order)
            for start in range(0, len(order), batch_size):
                idx = order[start:start + batch_size]
                xs, ys = [train_features[i] for i in idx], [targets[i] for i in idx]
                logits = head(pad_sequence(xs))
                if normalize_logits:
                    # The HTR-VT output uses LayerNorm across time and classes per line.
                    b = logits.transpose(0, 1)
                    logits = torch.nn.functional.layer_norm(b, b.shape[1:]).transpose(0, 1)
                loss = criterion(logits.log_softmax(-1), torch.cat(ys), torch.tensor([len(x) for x in xs]),
                                 torch.tensor([len(y) for y in ys]))
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite CTC loss')
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
                opt.step()
        with torch.no_grad():
            # The optional per-line LayerNorm is order preserving at inference.
            predictions = [''.join(by_id[i] for i in head(x).argmax(1).unique_consecutive().tolist() if i) for x in val_features]
            edits = sum(edit_distance(p, r['text']) for p, r in zip(predictions, val, strict=True))
        history.append({'epoch': epoch, 'validation_edits': edits, 'validation_cer': edits / ref_chars})
        if edits < best_edits:
            best_edits, best_epoch = edits, epoch
            best = {k: v.detach().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(best)
    return {'seed': seed, 'epochs': epochs, 'batch_size': batch_size, 'learning_rate': learning_rate,
            'train_lines': len(targets), 'validation_lines': len(val), 'trained_parameters': sum(p.numel() for p in head.parameters()),
            'best_epoch': best_epoch, 'validation_reference_chars': ref_chars, 'history': history}
