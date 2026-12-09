"""Pure-PyTorch historical Devanagari manuscript line augmentation.

Operates on deterministic `[1, H, W]` float32 tensors in `[0.0, 1.0]` and preserves
shape and pixel range. Never applies random erasing so fine *anusvāra*, *candrabindu*,
and *virāma* marks are never deleted during training.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

VALID_AUG_PROFILES = ("default", "scribe_v2")

_OPS: tuple[tuple[str, float], ...] = (
    ("affine", 0.35),
    ("morph", 0.25),
    ("show_through", 0.20),
    ("ruling", 0.15),
    ("shading", 0.25),
    ("gamma", 0.25),
    ("blur", 0.20),
    ("noise", 0.20),
)

_OPS_SCRIBE_V2: tuple[tuple[str, float], ...] = (
    ("affine_scribe", 0.45),
    ("morph", 0.30),
    ("halftone_descreen", 0.25),
    ("ink_fade_cols", 0.25),
    ("show_through", 0.20),
    ("ruling", 0.15),
    ("shading", 0.30),
    ("gamma", 0.30),
    ("blur", 0.20),
    ("noise", 0.20),
)

_BAYER_4X4 = (
    (0, 8, 2, 10),
    (12, 4, 14, 6),
    (3, 11, 1, 9),
    (15, 7, 13, 5),
)


def _u(lo: float, hi: float) -> float:
    return float(torch.empty(()).uniform_(lo, hi))


def _apply_affine(
    im: torch.Tensor,
    *,
    sx: float,
    sy: float,
    shear_x: float,
    tilt_y: float,
    tx_px: float,
    ty_px: float,
) -> torch.Tensor:
    _, h, w = im.shape
    tx = tx_px * (2.0 / max(w, 1))
    ty = ty_px * (2.0 / max(h, 1))
    theta = torch.tensor(
        [[[1.0 / sx, shear_x, tx], [tilt_y, 1.0 / sy, ty]]],
        dtype=im.dtype,
        device=im.device,
    )
    grid = F.affine_grid(theta, (1, 1, h, w), align_corners=False)
    return F.grid_sample(
        im.unsqueeze(0),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).squeeze(0)


def _op_affine(im: torch.Tensor) -> torch.Tensor:
    return _apply_affine(
        im,
        sx=_u(0.96, 1.04),
        sy=_u(0.94, 1.06),
        shear_x=_u(-0.04, 0.04),
        tilt_y=_u(-0.015, 0.015),
        tx_px=_u(-4.0, 4.0),
        ty_px=_u(-3.0, 3.0),
    )


def _op_affine_scribe(im: torch.Tensor) -> torch.Tensor:
    return _apply_affine(
        im,
        sx=_u(0.86, 1.14),
        sy=_u(0.90, 1.10),
        shear_x=_u(-0.10, 0.10),
        tilt_y=_u(-0.025, 0.025),
        tx_px=_u(-6.0, 6.0),
        ty_px=_u(-4.0, 4.0),
    )


def _op_morph(im: torch.Tensor) -> torch.Tensor:
    x = im.unsqueeze(0)
    if torch.rand(()) < 0.5:
        morphed = F.max_pool2d(x, 3, stride=1, padding=1)
    else:
        morphed = -F.max_pool2d(-x, 3, stride=1, padding=1)
    return im + _u(0.4, 0.85) * (morphed.squeeze(0) - im)


def _op_show_through(im: torch.Tensor) -> torch.Tensor:
    _, h, w = im.shape
    ghost = torch.flip(im, dims=(2,)).unsqueeze(0)
    ghost = F.avg_pool2d(ghost, 5, stride=1, padding=2).squeeze(0)
    dy = int(_u(-h / 6.0, h / 6.0))
    dx = int(_u(0.0, max(w, 1)))
    ghost = torch.roll(ghost, shifts=(dy, dx), dims=(1, 2))
    return torch.maximum(im, _u(0.06, 0.18) * ghost)


def _op_ruling(im: torch.Tensor) -> torch.Tensor:
    _, h, w = im.shape
    out = im
    yy = torch.arange(h, dtype=im.dtype, device=im.device).unsqueeze(1)
    xs = torch.arange(w, dtype=im.dtype, device=im.device)
    for _ in range(int(torch.randint(1, 3, (1,)).item())):
        centers = _u(0.0, max(h - 1, 1)) + xs * (_u(-2.0, 2.0) / max(w - 1, 1))
        dist = (yy - centers.unsqueeze(0)).abs()
        band = (_u(0.8, 1.8) - dist).clamp(0.0, 1.0)
        out = torch.maximum(out, _u(0.08, 0.22) * band.unsqueeze(0))
    return out


def _op_shading(im: torch.Tensor) -> torch.Tensor:
    _, h, w = im.shape
    grid_w = max(2, w // 192 + 2)
    field = 1.0 - torch.rand(1, 1, 2, grid_w, dtype=im.dtype, device=im.device) * _u(0.08, 0.30)
    field = F.interpolate(field, size=(h, w), mode="bilinear", align_corners=True).squeeze(0)
    return 1.0 - (1.0 - im).clamp(0.0, 1.0) * field


def _op_gamma(im: torch.Tensor) -> torch.Tensor:
    paper = (1.0 - im).clamp(1e-6, 1.0)
    return 1.0 - paper.pow(_u(0.7, 1.45))


def _op_blur(im: torch.Tensor) -> torch.Tensor:
    sigma = _u(0.25, 0.75)
    coords = torch.tensor([-1.0, 0.0, 1.0], dtype=im.dtype, device=im.device)
    g1d = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    kernel = torch.outer(g1d, g1d)
    kernel = (kernel / kernel.sum()).view(1, 1, 3, 3)
    return F.conv2d(im.unsqueeze(0), kernel, padding=1).squeeze(0)


def _op_noise(im: torch.Tensor) -> torch.Tensor:
    return im + torch.randn_like(im) * _u(0.01, 0.03)


def _op_halftone_descreen(im: torch.Tensor) -> torch.Tensor:
    _, h, w = im.shape
    bayer = (torch.tensor(_BAYER_4X4, dtype=im.dtype, device=im.device) + 0.5) / 16.0
    tiled = bayer.repeat((h + 3) // 4, (w + 3) // 4)[:h, :w].unsqueeze(0)
    paper = (1.0 - im).clamp(0.0, 1.0)
    halftone_ink = (paper <= tiled).to(im.dtype)
    descreened = F.avg_pool2d(halftone_ink.unsqueeze(0), 3, stride=1, padding=1).squeeze(0)
    return im + _u(0.45, 0.85) * (descreened - im)


def _op_ink_fade_cols(im: torch.Tensor) -> torch.Tensor:
    _, _, w = im.shape
    xs = torch.arange(w, dtype=im.dtype, device=im.device)
    attenuation = torch.ones_like(xs)
    for _ in range(int(torch.randint(1, 4, (1,)).item())):
        center = _u(0.0, max(w - 1, 1))
        sigma = _u(max(w * 0.02, 4.0), max(w * 0.10, 12.0))
        fade = _u(0.35, 0.70)
        band = torch.exp(-0.5 * ((xs - center) / sigma) ** 2)
        attenuation = attenuation * (1.0 - fade * band)
    return im * attenuation.view(1, 1, w)


_OP_FUNCS = {
    "affine": _op_affine,
    "affine_scribe": _op_affine_scribe,
    "morph": _op_morph,
    "halftone_descreen": _op_halftone_descreen,
    "ink_fade_cols": _op_ink_fade_cols,
    "show_through": _op_show_through,
    "ruling": _op_ruling,
    "shading": _op_shading,
    "gamma": _op_gamma,
    "blur": _op_blur,
    "noise": _op_noise,
}

_PROFILE_OPS = {
    "default": _OPS,
    "scribe_v2": _OPS_SCRIBE_V2,
}


def augment_line_tensor(
    tensor: torch.Tensor,
    *,
    invert: bool = False,
    p: float = 0.75,
    max_ops: int = 3,
    profile: str = "default",
) -> torch.Tensor:
    """Apply up to ``max_ops`` gentle historical-document augmentations to a `[1, H, W]` line tensor."""
    if profile not in _PROFILE_OPS:
        raise ValueError(f"Unknown augmentation profile {profile!r}; expected one of {VALID_AUG_PROFILES}")
    if torch.rand(()) >= p:
        return tensor
    chosen = [name for name, prob in _PROFILE_OPS[profile] if prob > 0.0 and torch.rand(()) < prob]
    if not chosen:
        return tensor
    if len(chosen) > max_ops:
        keep = sorted(torch.randperm(len(chosen))[:max_ops].tolist())
        chosen = [chosen[i] for i in keep]

    im = tensor if invert else (1.0 - tensor)
    for name in chosen:
        im = _OP_FUNCS[name](im)
    im = im.clamp(0.0, 1.0)
    return im if invert else (1.0 - im)
