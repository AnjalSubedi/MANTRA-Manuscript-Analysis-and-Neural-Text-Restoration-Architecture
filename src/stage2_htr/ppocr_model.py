"""MANTRA Stage 2 wrapper around Kraken's PP-OCRv6 Small CTC recognizer with optional auxiliary heads."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from stage2_htr.orthography import NUM_AUX_CLASSES
from stage2_htr.ppocr.network import MODEL_VARIANTS, WIDTH_SUBSAMPLING, _lengths_and_mask, build_recognizer
from stage2_htr.ppocr.nrtr import NRTRHead


VALID_AUX_MODES = ("none", "orthographic", "generic_coarse")


class PPOCRv6CTC(nn.Module):
    """Variable-width PP-OCRv6 CTC recognizer matching CRNN's `[T, B, C]` interface.

    Supports three training supervision modes:
      - ``aux_mode="none"``: plain PP-OCRv6 CTC.
      - ``aux_mode="orthographic"``: shared backbone + LightSVTR neck with a parallel
        Devanagari orthographic auxiliary CTC head (discarded at inference).
      - ``aux_mode="generic_coarse"``: matched-parameter non-linguistic auxiliary head
        ablation (discarded at inference).

    Optionally attaches Kraken 7.1.1's Guided Training of CTC decoder (``use_gtc=True``),
    a 4-layer teacher-forced NRTR attention head over backbone features that is also
    used only during training and discarded at inference.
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
        use_gtc: bool = False,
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
        self.use_gtc = bool(use_gtc)

        self.recognizer = build_recognizer(variant, num_classes)
        neck_dim = self.recognizer.neck.out_channels
        if aux_mode != "none":
            self.aux_head = nn.Linear(neck_dim, num_aux_classes)
            nn.init.trunc_normal_(self.aux_head.weight, std=0.02)
            nn.init.zeros_(self.aux_head.bias)
        else:
            self.aux_head = None

        if self.use_gtc:
            nrtr_cfg = MODEL_VARIANTS[variant]["nrtr"]
            self.nrtr_bos = num_classes
            self.nrtr_eos = num_classes + 1
            self.nrtr_vocab_size = num_classes + 2
            self.nrtr_head = NRTRHead(
                in_channels=self.recognizer.backbone.out_channels,
                vocab_size=self.nrtr_vocab_size,
                d_model=nrtr_cfg["dim"],
                num_decoder_layers=nrtr_cfg["num_decoder_layers"],
                max_len=2048,
            )
        else:
            self.nrtr_bos = None
            self.nrtr_eos = None
            self.nrtr_vocab_size = 0
            self.nrtr_head = None

    def output_lengths(self, processed_widths: torch.Tensor) -> torch.Tensor:
        """Compute valid CTC steps for each sample width before right-padding."""
        return (processed_widths // self.width_stride).clamp(min=1)

    def _encode_train(
        self, images: torch.Tensor, processed_widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        return seq, out_lens.to(device="cpu", dtype=torch.long), feat, mask

    def _encode_sequence(
        self, images: torch.Tensor, processed_widths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq, out_lens_cpu, _, _ = self._encode_train(images, processed_widths)
        return seq, out_lens_cpu

    def compute_gtc_loss(
        self,
        feat: torch.Tensor,
        mask: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute label-smoothed teacher-forced NRTR attention loss sharing backbone features."""
        if self.nrtr_head is None:
            raise RuntimeError("compute_gtc_loss called on PPOCRv6CTC with use_gtc=False")
        lengths_list = target_lengths.tolist()
        max_len = max(lengths_list) if lengths_list else 0
        padded = torch.zeros(len(lengths_list), max_len + 2, dtype=torch.long, device=feat.device)
        padded[:, 0] = self.nrtr_bos
        if lengths_list:
            splits = targets.to(device=feat.device, dtype=torch.long).split(lengths_list)
            for idx, seq_ids in enumerate(splits):
                n = seq_ids.numel()
                if n > 0:
                    padded[idx, 1:1 + n] = seq_ids
                padded[idx, 1 + n] = self.nrtr_eos
        nrtr_logits = self.nrtr_head(feat, padded[:, :-1], memory_mask=mask)
        return F.cross_entropy(
            nrtr_logits.float().reshape(-1, nrtr_logits.shape[-1]),
            padded[:, 1:].reshape(-1),
            ignore_index=0,
            label_smoothing=0.1,
        )

    def forward_train(
        self,
        images: torch.Tensor,
        processed_widths: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """Forward pass returning CTC log_probs, optional aux log_probs, and backbone features/mask."""
        seq, input_lengths, feat, mask = self._encode_train(images, processed_widths)
        logits = self.recognizer.head(seq)
        log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1).contiguous()
        aux_log_probs = None
        if return_aux and self.aux_head is not None:
            aux_logits = self.aux_head(seq)
            aux_log_probs = aux_logits.float().log_softmax(dim=-1).transpose(0, 1).contiguous()
        return log_probs, input_lengths, aux_log_probs, feat, mask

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
        seq, input_lengths, _, _ = self._encode_train(images, processed_widths)
        logits = self.recognizer.head(seq)  # (N, W', C)
        log_probs = logits.float().log_softmax(dim=-1).transpose(0, 1).contiguous()
        if return_aux:
            aux_log_probs = None
            if self.aux_head is not None:
                aux_logits = self.aux_head(seq)
                aux_log_probs = aux_logits.float().log_softmax(dim=-1).transpose(0, 1).contiguous()
            return log_probs, input_lengths, aux_log_probs
        return log_probs, input_lengths
