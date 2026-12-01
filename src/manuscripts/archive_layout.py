"""Find the main writing block and its line rows in an archival scan."""

import math

import cv2
import numpy as np
from PIL import Image


def _contrast(image, bounds):
    x0, y0, x1, y1 = bounds
    gray = np.asarray(image.convert("L"))[y0:y1, x0:x1]
    height, width = gray.shape
    if min(height, width) < 8:
        raise ValueError("Archival text region is too small")
    window = max(9, min(51, (round(width * 0.055) | 1)))
    background = cv2.blur(gray, (window, window))
    ink = cv2.subtract(background, gray)
    positive = ink[ink >= 8]
    if not positive.size:
        raise ValueError("No writing detected in the archival text region")
    threshold = round(np.clip(np.percentile(positive, 55) * 0.8, 9, 33))
    mask = (ink >= threshold).astype(np.uint8)
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, max(8, round(width * 0.80))), np.uint8))
    vertical = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((max(8, round(height * 0.60)), 1), np.uint8))
    rules = cv2.dilate(horizontal | vertical, np.ones((3, 3), np.uint8))
    ink[rules != 0] = 0
    return ink, threshold


def _rough_region(image):
    width, height = image.size
    gray = np.asarray(image.convert("L"))
    margin_x, margin_y = max(1, round(width * 0.021)), max(1, round(height * 0.023))
    # On a dark scan bed, select the folio before estimating text density.
    if np.mean(gray[::max(1, height // 25), :margin_x] < 75) > 0.55:
        _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        _, _, components, _ = cv2.connectedComponentsWithStats(bright, 8)
        if len(components) > 1:
            x, y, w, h, area = map(int, max(components[1:], key=lambda item: item[4]))
            if area > gray.size * 0.15:
                inset_x, inset_y = max(2, round(w * 0.025)), max(2, round(h * 0.029))
                return (x + inset_x, y + inset_y, x + w - inset_x, y + h - inset_y)
    return margin_x, margin_y, width - margin_x, height - margin_y


def _text_band(ink, threshold):
    height, width = ink.shape
    mask = ink >= threshold
    strip_density = np.stack([part.mean(axis=1) for part in np.array_split(mask, 10, axis=1) if part.size])
    row_signal = np.minimum(strip_density, 0.60).mean(axis=0)
    active = (row_signal > max(0.017, np.percentile(row_signal, 90) * 0.29)).astype(np.uint8)
    gap = max(5, round(height * 0.048))
    joined = cv2.morphologyEx(active.reshape(-1, 1), cv2.MORPH_CLOSE, np.ones((gap, 1), np.uint8))
    transitions = np.diff(np.r_[0, joined.ravel(), 0].astype(int))
    bands = list(zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)))
    if not bands:
        raise ValueError("No contiguous archival writing block; set roi_fraction")
    top, bottom = max(bands, key=lambda pair: row_signal[slice(*pair)].sum())
    vertical_pad = max(4, round(height * 0.019))
    top, bottom = max(0, int(top) - vertical_pad), min(height, int(bottom) + vertical_pad)
    col_signal = mask[top:bottom].mean(axis=0)
    columns = np.flatnonzero(col_signal > max(0.02, np.percentile(col_signal, 85) * 0.20))
    if not columns.size:
        raise ValueError("Archival writing block has no usable columns; set roi_fraction")
    horizontal_pad = max(5, round(width * 0.030))
    return (max(0, int(columns[0]) - horizontal_pad), top,
            min(width, int(columns[-1]) + horizontal_pad + 1), bottom)


def _projection(mask, angle_degrees=None):
    height, width = mask.shape
    center = (width - 1) / 2
    if angle_degrees is None:
        profiles = []
        for columns in np.array_split(np.arange(width), min(12, max(3, width // 22))):
            signal = mask[:, columns].mean(axis=1)
            profiles.append((float(columns.mean()) - center, np.minimum(signal, 0.75)))
        pad = math.ceil(width * 0.14) + 2
        scores = []
        for slope in np.arange(-0.26, 0.261, 0.01):
            profile = np.zeros(height + 2 * pad)
            for position, signal in profiles:
                start = pad - round(position * slope)
                profile[start:start + height] += signal
            smooth = np.convolve(profile, [0.25, 0.5, 0.25], mode="same")
            scores.append(np.square(np.diff(smooth)).sum() / (1 + abs(slope)))
        slope = float(np.arange(-0.26, 0.261, 0.01)[int(np.argmax(scores))])
    else:
        if not -24 <= angle_degrees <= 24:
            raise ValueError("skew_degrees must be between -24 and 24")
        slope = math.tan(math.radians(angle_degrees))
    offsets = np.rint((np.arange(width) - center) * slope).astype(np.int32)
    yy, xx = np.nonzero(mask)
    pad = int(np.max(np.abs(offsets))) + 1
    profile = np.bincount(yy - offsets[xx] + pad, minlength=height + 2 * pad) / width
    return profile, pad, offsets, slope


def _headlines(profile, width):
    smooth = np.convolve(profile, [0.22, 0.56, 0.22], mode="same")
    strongest = float(smooth.max())
    if strongest < 0.022:
        raise ValueError("Archival line projection is too weak; set explicit headlines")
    active = np.flatnonzero(smooth > strongest * 0.24)
    minimum = max(6, round(width * 0.009))
    if active[-1] - active[0] < max(12, minimum * 1.4):
        return [int(smooth.argmax())], max(12, int(active[-1] - active[0]) + 9)
    signal = smooth[active[0]:active[-1] + 1]
    centered = signal - signal.mean()
    correlation = np.correlate(centered, centered, mode="full")[len(signal) - 1:]
    upper = min(max(28, round(width * 0.12)), len(signal) // 2, 130)
    peaks = [i for i in range(minimum, upper)
             if correlation[i] > 0 and correlation[i] >= correlation[i - 1] and correlation[i] > correlation[i + 1]]
    if not peaks:
        raise ValueError("Could not estimate archival line spacing; set explicit headlines")
    best = max(correlation[i] for i in peaks)
    pitch = next(i for i in peaks if correlation[i] >= best * 0.68)
    candidates = np.flatnonzero((smooth[1:-1] >= smooth[:-2]) & (smooth[1:-1] > smooth[2:])) + 1
    if not candidates.size:
        raise ValueError("No archival line peaks were detected")
    cutoff = max(0.018, np.percentile(smooth[candidates], 74) * 0.45, strongest * 0.20)
    chosen = []
    for row in sorted(candidates[smooth[candidates] >= cutoff], key=lambda y: smooth[y], reverse=True):
        if all(abs(int(row) - other) > max(4, pitch * 0.58) for other in chosen):
            chosen.append(int(row))
    if not chosen:
        raise ValueError("No archival line peaks were detected")
    return sorted(chosen), pitch


def archival_layout(image, override):
    """Return the line centres and a small detection raster, without warping the scan."""
    width, height = image.size
    scale = min(1.0, 1900 / max(width, height))
    aw, ah = max(1, round(width * scale)), max(1, round(height * scale))
    small = image.resize((aw, ah), Image.Resampling.LANCZOS)
    if "roi_fraction" in override:
        bounds = tuple(round(float(value) * size) for value, size in zip(override["roi_fraction"], (aw, ah, aw, ah)))
        if len(override["roi_fraction"]) != 4 or not (0 <= bounds[0] < bounds[2] <= aw and 0 <= bounds[1] < bounds[3] <= ah):
            raise ValueError("ROI fractions must describe a positive area inside the scan")
        x0, y0, x1, y1 = bounds
        ink, threshold = _contrast(small, bounds)
    else:
        bounds = _rough_region(small)
        ink, threshold = _contrast(small, bounds)
        left, top, right, bottom = _text_band(ink, threshold)
        ink = ink[top:bottom, left:right]
        x0, y0, x1, y1 = bounds[0] + left, bounds[1] + top, bounds[0] + right, bounds[1] + bottom
    profile, pad, offsets, slope = _projection(ink >= threshold, override.get("skew_degrees"))
    if "headlines_fraction" in override:
        middle_rows = [round(value * ah) for value in override["headlines_fraction"]]
        if not middle_rows or middle_rows != sorted(set(middle_rows)) or any(not y0 <= y < y1 for y in middle_rows):
            raise ValueError("Explicit headlines must be increasing and within the archival region")
        pitch = float(np.median(np.diff(middle_rows))) if len(middle_rows) > 1 else y1 - y0
    else:
        positions, pitch = _headlines(profile, x1 - x0)
        middle_rows = [y0 + position - pad for position in positions if y0 <= y0 + position - pad < y1]
        if not middle_rows:
            raise ValueError("No archival line peaks lie within the writing block")
    gray = np.full((ah, aw), 255, dtype=np.uint8)
    gray[y0:y1, x0:x1] = 255 - ink
    layout = {"roi": [math.floor(x0 * width / aw), math.floor(y0 * height / ah),
                      math.ceil(x1 * width / aw), math.ceil(y1 * height / ah)],
              "headlines": [round(y * height / ah) for y in middle_rows],
              "pitch": pitch * height / ah, "ink_threshold": 256 - threshold,
              "skew_degrees": round(math.degrees(math.atan(slope * aw * height / (width * ah))), 3),
              "analysis_size": [aw, ah]}
    return layout, gray, (x0, y0, x1, y1), middle_rows, offsets
