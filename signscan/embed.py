"""Sign-embedded inpainting (SEI): the watermark is written only into the signs of the initial noise inside the
inpainted region, and the inpainted region is pasted back onto the original photograph.

For a position i of the latent, z_T[i] = s[i] * |n[i]| inside the region and z_T[i] = n[i] outside, where
n ~ N(0, I) and s = PRNG(K) in {-1, +1} is generated from the secret identifier K. Since the signs are
independent, equally likely and independent of n, z_T still follows N(0, I).
"""
from __future__ import annotations

import os

import numpy as np

from .utils import as_array, as_mask

LATENT_SHAPE = (4, 64, 64)
CELL = 8                                   # each latent cell corresponds to an 8x8 block of pixels


def new_key() -> str:
    """A random 256-bit secret identifier K, as a hex string. The service provider keeps it secret."""
    return os.urandom(32).hex()


def key_signs(key: str, shape=LATENT_SHAPE) -> np.ndarray:
    """Watermark signs s = PRNG(K) in {-1, +1}, generated with a NumPy PCG64 generator seeded by K."""
    bits = np.random.default_rng(int(key, 16)).integers(0, 2, size=shape)
    return np.where(bits > 0, 1, -1).astype(np.int8)


def latent_mask(mask) -> np.ndarray:
    """Latent cells that contain at least one pixel of the region. mask: 512x512 -> (64, 64) bool."""
    m = as_mask(mask)
    h, w = m.shape
    return m.reshape(h // CELL, CELL, w // CELL, CELL).max(axis=(1, 3))


def gaussian_noise(seed: int, shape=LATENT_SHAPE) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def watermark_noise(signs: np.ndarray, lmask: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Initial noise of SEI: s * |n| in all channels of the cells in lmask, and n elsewhere."""
    return np.where(lmask[None], signs * np.abs(noise), noise).astype(np.float32)


def paste_back(image, generated, mask) -> np.ndarray:
    """y = M * g + (1 - M) * x, which keeps every pixel outside the region identical to the original photograph."""
    m = as_mask(mask)[..., None].astype(np.float32)
    return (as_array(image) * (1 - m) + as_array(generated) * m).round().astype(np.uint8)
