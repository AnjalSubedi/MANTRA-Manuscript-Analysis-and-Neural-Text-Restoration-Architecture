# -*- coding: utf-8 -*-
"""
MANTRA Stage 2.3 — Image Transforms for HTR Line Images.

Deterministic preprocessing only (no augmentation).
Converts raw PNG line images into grayscale float32 tensors [1, H, W]
with aspect-ratio-preserving resize to a fixed height.
"""
import logging
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch

logger = logging.getLogger(__name__)


def load_image(path: str) -> Image.Image:
    """Open an image file and convert to 8-bit grayscale ('L' mode).

    Args:
        path: Absolute or project-relative path to a PNG file.

    Returns:
        PIL Image in mode 'L'.

    Raises:
        FileNotFoundError: if the path does not exist.
        Exception: for corrupt / unreadable files.
    """
    with Image.open(path) as img:
        # Conversion forces pixel decoding and detaches the result from the
        # file handle, including when the source is already grayscale.
        return img.convert("L")


def is_halftone_dithered(
    img: Image.Image,
    *,
    binary_frac_threshold: float = 0.98,
    jump_density_threshold: float = 0.10,
) -> bool:
    """Return True if an image appears to be a 1-bit halftone-dithered scan."""
    arr = np.asarray(img.convert("L"), dtype=np.uint8)
    if arr.shape[0] < 4 or arr.shape[1] < 4:
        return False
    binary_frac = float(((arr <= 5) | (arr >= 250)).mean())
    if binary_frac < binary_frac_threshold:
        return False
    arr_i16 = arr.astype(np.int16)
    hf = 0.5 * (
        float((np.abs(np.diff(arr_i16, axis=1)) > 128).mean())
        + float((np.abs(np.diff(arr_i16, axis=0)) > 128).mean())
    )
    return hf >= jump_density_threshold


def descreen_halftone_image(img: Image.Image) -> tuple[Image.Image, bool]:
    """Apply resolution-adaptive Gaussian inverse-halftoning when dithered 1-bit scans are detected."""
    if not is_halftone_dithered(img):
        return img, False
    radius = max(1.0, min(2.5, img.height / 64.0))
    return img.filter(ImageFilter.GaussianBlur(radius=radius)), True


def resize_to_height(img: Image.Image, target_height: int) -> Image.Image:
    """Resize so height == target_height while preserving aspect ratio.

    Width is scaled proportionally using high-quality Lanczos resampling.
    The original aspect ratio is preserved exactly — no stretching or
    squeezing in either dimension.

    Args:
        img: Grayscale PIL Image.
        target_height: Desired output height in pixels (e.g. 64).

    Returns:
        Resized PIL Image with height == target_height.
    """
    orig_w, orig_h = img.size
    if target_height <= 0:
        raise ValueError("target_height must be positive")
    if orig_h == target_height:
        return img
    scale = target_height / orig_h
    new_w = max(1, round(orig_w * scale))
    return img.resize((new_w, target_height), Image.LANCZOS)


def image_to_tensor(img: Image.Image, invert: bool = False) -> torch.Tensor:
    """Convert a grayscale PIL Image to a float32 tensor [1, H, W] in [0, 1].

    Pixel convention (default, invert=False):
        Background → high values (≈1.0, white)
        Text       → low values  (≈0.0, dark)

    If ``invert=True`` the pixel values are flipped (1 − pixel) so that
    text becomes bright and background becomes dark.

    Args:
        img: Grayscale PIL Image in mode 'L'.
        invert: Whether to invert pixel values.

    Returns:
        torch.Tensor of shape [1, H, W], dtype float32, range [0, 1].
    """
    # Convert to float [0, 1]
    tensor = torch.from_numpy(
        # numpy array is uint8 [H, W]
        np.array(img, dtype="float32") / 255.0
    )
    if invert:
        tensor = 1.0 - tensor
    # Add channel dimension → [1, H, W]
    return tensor.unsqueeze(0)


def preprocess_image(
    path: str,
    target_height: int = 64,
    max_width: int | None = None,
    invert: bool = False,
    pad_horizontal: int = 0,
    descreen_halftone: bool = False,
) -> tuple[torch.Tensor | None, tuple[int, int], tuple[int, int]]:
    """End-to-end image preprocessing pipeline.

    Steps:
        1. Load image and convert to grayscale.
        2. Resize to ``target_height`` preserving aspect ratio.
        3. Optionally add ``pad_horizontal`` white background pixels on left and right.
        4. If ``max_width`` is set and the resized width exceeds it,
           the sample is **skipped** (returns None) — the image is never
           cropped or horizontally squeezed.
        5. Convert to float32 tensor [1, H, W] in [0, 1].

    Args:
        path: Path to the image file.
        target_height: Fixed output height in pixels.
        max_width: Optional width cap.  Images wider than this after
            height-based resize are **rejected** (function returns None
            for the tensor) so the caller can skip/report them.
            ``None`` means no limit.
        invert: Whether to invert pixel values.
        pad_horizontal: Optional horizontal border padding in pixels on each side.

    Returns:
        A 3-tuple ``(tensor, original_size, processed_size)`` where sizes
        are ``(width, height)`` pairs.  If the image exceeds ``max_width``,
        the tensor is ``None`` and ``processed_size`` is ``(0, 0)``.
    """
    if pad_horizontal < 0:
        raise ValueError("pad_horizontal must be nonnegative")
    img = load_image(path)
    original_size = img.size  # (W, H)
    if descreen_halftone:
        img, _ = descreen_halftone_image(img)

    img = resize_to_height(img, target_height)
    if pad_horizontal > 0:
        img = ImageOps.expand(img, (pad_horizontal, 0, pad_horizontal, 0), fill=255)
    processed_w, processed_h = img.size

    # Width cap — skip over-wide images instead of distorting them
    if max_width is not None and processed_w > max_width:
        logger.warning(
            "Image %s exceeds max_width after resize (%d > %d) — skipped.",
            path, processed_w, max_width,
        )
        return None, original_size, (0, 0)

    tensor = image_to_tensor(img, invert=invert)
    return tensor, original_size, (processed_w, processed_h)
