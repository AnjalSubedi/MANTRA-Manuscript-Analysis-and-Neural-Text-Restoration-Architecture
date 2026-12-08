"""MANTRA Stage 2 wrapper around Kraken's PP-OCRv6 Small CTC recognizer with optional auxiliary heads."""

from __future__ import annotations

import torch
from torch import nn

from stage2_htr.orthography import NUM_AUX_CLASSES
from stage2_htr.ppocr.network import WIDTH_SUBSAMPLING, _lengths_and_mask, build_recognizer


VALID_AUX_MODES = ("none", "orthographic", "generic_coarse")


class PPOCRv6CTC(nn.Module):
    """Variable-width PP-OCRv6 CTC recognizer matching CRNN's `[T, B, C]` interface.

    Supports three training supervision modes:
      - ``aux_mode="none"``: plain PP-OCRv6 CTC.
      - ``aux_mode="orthographic"``: shared backbone + LightSVTR neck with a parallel
        Devanagari orthographic auxiliary CTC head (discarded at inference).
      - ``aux_mode="generic_coarse"``: matched-parameter non-linguistic auxiliary head
        ablation (discarded at inference).
    """

    width_stride = WIDTH_SUBSAMPLING

    def __init__(
        self,
        num_classes: int,
        *,
        image_height: int = 96,
        variant: str = "small",
        aux_mode: str = "none",
        num_aux_classes: int = NUM_AUX_CLASSES,
    ):
        super().__init__()
        if image_height < 16 or image_height % 16 != 0:
            raise ValueError("PPOCRv6CTC image_height must be a positive multiple of 16 (e.g. 64 or 96)")
        if num_classes < 2:
            raise ValueError("num_classes must include blank and at least one character")
        if aux_mode not in VALID_AUX_MODES:
            raise ValueError(f"aux_mode must be one of {VALID_AUX_MODES}, got {aux_mode!r}")

        self.num_classes = num_classes
        self.image_height = image_height
        self.variant = variant
        self.aux_mode = aux_mode
        self.num_aux_classes = num_aux_classes if aux_mode != "none" else 0

        self.recognizer = build_recognizer(variant, num_classes)
        neck_dim = self.recognizer.neck.out_channels
        if aux_mode != "none":
            self.aux_head = nn.Linear(neck_dim, num_aux_classes)
            nn.init.trunc_normal_(self.aux_head.weight, std=0.02)
            nn.init.zeros_(self.aux_head.bias)
        else:
            self.aux_head = None

    def output_lengths(self, processed_widths: torch.Tensor) -> torch.Tensor:
        """Compute valid CTC steps for each sample width before right-padding."""
        return (processed_widths // self.width_stride).clamp(min=1)

    def _encode_sequence(
        self, images: torch.Tensor, processed_widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if images.ndim != 4 or images.shape[0] == 0 or images.shape[2] != self.image_height:
            raise ValueError(
                f"images must have shape [B, 1|3, {self.image_height}, W] for a nonempty batch"
            )
        if images.shape[1] == 1:
            x = images.expand(-1, 3, -1, -1)
        elif images.shape[1] == 3:
            x = images
        else:
            raise ValueError(f"Expected 1 or 3 image channels, got {images.shape[1]}")

        if processed_widths.shape != (images.shape[0],) or processed_widths.dtype not in (torch.int32, torch.int64):
            raise ValueError("processed_widths must contain one integer width per image")
        widths_cpu = processed_widths.to(device="cpu", dtype=torch.long)
        if ((widths_cpu < self.width_stride) | (widths_cpu > images.shape[-1])).any():
            raise ValueError(
                f"processed widths must be between {self.width_stride} and the padded image width"
            )

        w_in = x.shape[3]
        feat = self.recognizer.backbone(x)
        w_out = feat.shape[3]
        out_lens, mask = _lengths_and_mask(widths_cpu.to(feat.device), w_in, w_out, feat.device)
        seq = self.recognizer.neck(feat, mask)  # (N, W', Cn)
        return seq, out_lens.to(device="cpu", dtype=torch.long)

    def forward(
        self,
        images: torch.Tensor,
        processed_widths: torch.Tensor,
        *,
        return_aux: bool = False,
    ):
        """Return time-major log probs `[T, B, C]` and CPU int64 lengths `[B]`.

        When ``return_aux=True`` and ``self.aux_head`` is configured, also returns
        auxiliary time-major log probs `[T, B, C_aux]` as a 3rd tuple element.
        """
        seq, input_lengths = self._encode_sequence(images, processed_widths)
        logits = self.recognizer.head(seq)  # (N, W', C)
        log_probs = logits.log_softmax(dim=-1).transpose(0, 1).contiguous()
        if return_aux:
            aux_log_probs = None
            if self.aux_head is not None:
                aux_logits = self.aux_head(seq)
                aux_log_probs = aux_logits.log_softmax(dim=-1).transpose(0, 1).contiguous()
            return log_probs, input_lengths, aux_log_probs
        return log_probs, input_lengths
