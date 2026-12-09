"""CTC loss and greedy decoding for the Stage 2 recognizer."""

from itertools import groupby
import math

import numpy as np
import torch
from torch.nn import functional as F

from stage2_htr.dataset import decode_ids


def _checked_input_lengths(
    log_probs: torch.Tensor, input_lengths: torch.Tensor, blank_id: int,
) -> torch.Tensor:
    if log_probs.ndim != 3 or log_probs.shape[1] == 0:
        raise ValueError("log_probs must have shape [time, batch, classes] for a nonempty batch")
    if not 0 <= blank_id < log_probs.shape[2]:
        raise ValueError("blank_id must be a valid class index")
    if input_lengths.shape != (log_probs.shape[1],) or input_lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("input_lengths must contain one integer length per image")
    lengths = input_lengths.to(device="cpu", dtype=torch.long)
    if ((lengths < 1) | (lengths > log_probs.shape[0])).any():
        raise ValueError("input_lengths must be between 1 and the number of model time steps")
    return lengths


def ctc_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    *,
    blank_id: int = 0,
) -> torch.Tensor:
    """Compute mean CTC loss for flat targets and reject impossible alignments."""
    lengths = _checked_input_lengths(log_probs, input_lengths, blank_id)
    if targets.ndim != 1 or targets.dtype not in (torch.int32, torch.int64):
        raise ValueError("targets must be a flat integer tensor")
    if target_lengths.shape != lengths.shape or target_lengths.dtype not in (torch.int32, torch.int64):
        raise ValueError("target_lengths must contain one integer length per image")
    sizes = target_lengths.to(device="cpu", dtype=torch.long)
    if (sizes < 0).any() or sizes.sum().item() != targets.numel():
        raise ValueError("target_lengths must be nonnegative and sum to the number of target IDs")
    target_ids = targets.to(device="cpu", dtype=torch.long)
    if ((target_ids < 0) | (target_ids >= log_probs.shape[2]) | (target_ids == blank_id)).any():
        raise ValueError("target IDs must be valid nonblank class indices")

    # Equal neighbors need an intervening blank step within each target.
    repeated = torch.stack([
        (sequence[:-1] == sequence[1:]).sum()
        for sequence in target_ids.split(sizes.tolist())
    ])
    required = sizes + repeated
    impossible = (required > lengths).nonzero(as_tuple=True)[0].tolist()
    if impossible:
        details = ", ".join(
            f"sample {index}: needs {required[index].item()}, has {lengths[index].item()}"
            for index in impossible
        )
        raise ValueError(f"CTC alignment requires more input steps ({details})")

    if log_probs.dtype in (torch.float16, torch.bfloat16):
        log_probs = log_probs.float()
    return F.ctc_loss(
        log_probs, targets.to(device=log_probs.device, dtype=torch.long),
        lengths, sizes, blank=blank_id, reduction="mean",
    )


def greedy_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    id_to_char: dict[int, str],
    *,
    blank_id: int = 0,
) -> list[str]:
    """Decode the most likely class per valid step, merging repeats before stripping blanks."""
    lengths = _checked_input_lengths(log_probs, input_lengths, blank_id).tolist()
    paths = log_probs.argmax(dim=-1).transpose(0, 1).tolist()
    return [
        decode_ids([token for token, _ in groupby(path[:length]) if token != blank_id],
                   id_to_char, remove_blank=False)
        for path, length in zip(paths, lengths)
    ]


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    return a + math.log1p(math.exp(b - a)) if a >= b else b + math.log1p(math.exp(a - b))


def beam_search_decode(
    log_probs: torch.Tensor,
    input_lengths: torch.Tensor,
    id_to_char: dict[int, str],
    *,
    blank_id: int = 0,
    beam_width: int = 16,
    top_k: int = 10,
    blank_skip_prob: float = 0.995,
    lm=None,
    alpha: float = 0.0,
    beta: float = 0.0,
) -> list[str]:
    """Decode CTC log-probabilities via prefix beam search with optional character LM scoring."""
    if beam_width < 1 or top_k < 1:
        raise ValueError("beam_width and top_k must be >= 1")
    lengths = _checked_input_lengths(log_probs, input_lengths, blank_id).tolist()
    lp_np = log_probs.detach().to(device="cpu", dtype=torch.float32).numpy()
    num_classes = lp_np.shape[2]
    k_cand = min(top_k + 1, num_classes)
    blank_skip_lp = math.log(blank_skip_prob) if 0.0 < blank_skip_prob < 1.0 else math.inf
    use_lm = lm is not None and alpha != 0.0

    results: list[str] = []
    for batch_idx, length in enumerate(lengths):
        # prefix -> (log_p_blank, log_p_nonblank, lm_plus_beta_score)
        beams: dict[tuple[int, ...], list[float]] = {(): [0.0, -math.inf, 0.0]}
        sample_lp = lp_np[:length, batch_idx]
        for t in range(length):
            frame = sample_lp[t]
            p_b_t = float(frame[blank_id])
            if p_b_t > blank_skip_lp:
                for vals in beams.values():
                    vals[0] = _logaddexp(vals[0], vals[1]) + p_b_t
                    vals[1] = -math.inf
                continue

            if k_cand < num_classes:
                cand_ids = np.argpartition(frame, -k_cand)[-k_cand:].tolist()
            else:
                cand_ids = list(range(num_classes))

            next_beams: dict[tuple[int, ...], list[float]] = {}
            for prefix, (pb, pnb, lm_s) in beams.items():
                total_p = _logaddexp(pb, pnb)
                entry = next_beams.get(prefix)
                if entry is None:
                    next_beams[prefix] = [total_p + p_b_t, -math.inf, lm_s]
                else:
                    entry[0] = _logaddexp(entry[0], total_p + p_b_t)

                last_tok = prefix[-1] if prefix else -1
                for c in cand_ids:
                    if c == blank_id:
                        continue
                    p_c = float(frame[c])
                    if c == last_tok:
                        if pnb > -math.inf:
                            repeat_entry = next_beams.get(prefix)
                            if repeat_entry is None:
                                next_beams[prefix] = [-math.inf, pnb + p_c, lm_s]
                            else:
                                repeat_entry[1] = _logaddexp(repeat_entry[1], pnb + p_c)
                        if pb > -math.inf:
                            new_prefix = prefix + (c,)
                            n_entry = next_beams.get(new_prefix)
                            if n_entry is None:
                                new_lm = lm_s + (alpha * lm.log_prob(prefix, c) if use_lm else 0.0) + beta
                                next_beams[new_prefix] = [-math.inf, pb + p_c, new_lm]
                            else:
                                n_entry[1] = _logaddexp(n_entry[1], pb + p_c)
                    else:
                        new_prefix = prefix + (c,)
                        n_entry = next_beams.get(new_prefix)
                        if n_entry is None:
                            new_lm = lm_s + (alpha * lm.log_prob(prefix, c) if use_lm else 0.0) + beta
                            next_beams[new_prefix] = [-math.inf, total_p + p_c, new_lm]
                        else:
                            n_entry[1] = _logaddexp(n_entry[1], total_p + p_c)

            if len(next_beams) > beam_width:
                ranked = sorted(
                    next_beams.items(),
                    key=lambda item: _logaddexp(item[1][0], item[1][1]) + item[1][2],
                    reverse=True,
                )[:beam_width]
                beams = dict(ranked)
            else:
                beams = next_beams

        best_prefix = max(
            beams.items(),
            key=lambda item: _logaddexp(item[1][0], item[1][1]) + item[1][2],
        )[0]
        results.append(decode_ids(list(best_prefix), id_to_char, remove_blank=False))
    return results
