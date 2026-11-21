"""Image input and output, JPEG compression, and an overlay of the localized region."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

SIZE = 512
BLUE = np.array([0, 114, 178], np.float32)          # Okabe-Ito blue, distinguishable under color vision deficiency


def _square(im: Image.Image, size: int, resample) -> Image.Image:
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((size, size), resample) if im.size != (size, size) else im


def load_image(path: str, size: int = SIZE) -> np.ndarray:
    """RGB image, center-cropped to a square and resized to size x size. Returns uint8 (size, size, 3)."""
    return np.asarray(_square(Image.open(path).convert("RGB"), size, Image.LANCZOS))


def load_mask(path: str, size: int = SIZE) -> np.ndarray:
    """Mask with the same crop as load_image; pixels brighter than 127 are inside the region. Returns bool."""
    return np.asarray(_square(Image.open(path).convert("L"), size, Image.NEAREST)) > 127


def save_image(image: np.ndarray, path: str, quality: int = 95):
    Image.fromarray(as_array(image)).save(path, quality=quality)


def as_array(image) -> np.ndarray:
    if isinstance(image, Image.Image):
        image = np.asarray(image.convert("RGB"))
    image = np.asarray(image)
    if image.shape != (SIZE, SIZE, 3) or image.dtype != np.uint8:
        raise ValueError(f"expected a uint8 RGB image of shape ({SIZE}, {SIZE}, 3), got {image.dtype} {image.shape}")
    return image


def as_mask(mask) -> np.ndarray:
    if isinstance(mask, Image.Image):
        mask = np.asarray(mask.convert("L")) > 127
    mask = np.asarray(mask)
    if mask.shape != (SIZE, SIZE):
        raise ValueError(f"expected a mask of shape ({SIZE}, {SIZE}), got {mask.shape}")
    return mask.astype(bool) if mask.dtype == bool or mask.max() <= 1 else mask > 127


def jpeg(image, quality: int) -> np.ndarray:
    """JPEG compression with Pillow at the given quality factor, decoded back to RGB."""
    buf = io.BytesIO()
    Image.fromarray(as_array(image)).save(buf, format="JPEG", quality=quality)
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def overlay(image, cells: np.ndarray, opacity: float = 0.75) -> np.ndarray:
    """Gray version of the image with the localized cells (64x64 bool) filled in blue."""
    x = as_array(image).astype(np.float32)
    gray = (x @ np.array([0.299, 0.587, 0.114], np.float32))[..., None].repeat(3, 2)
    m = np.kron(np.asarray(cells, bool), np.ones((SIZE // cells.shape[0],) * 2, bool))[..., None]
    out = np.where(m, (1 - opacity) * gray + opacity * BLUE, gray)
    return out.round().clip(0, 255).astype(np.uint8)
