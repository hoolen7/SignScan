"""Multi-scale scan detection (MSD).

Window statistic: for a square latent window W, Z_W = sum_{i in W} s_i * zhat_i / sqrt(sum_{i in W} zhat_i^2),
summed over all channels. Under H0 (the image is independent of K), Z_W has mean 0 and variance 1 given zhat,
for every window size.

Scan statistic: T = max Z_W over square windows with side lengths of 4, 6, 8, 12 and 16 latent cells
(32 to 128 pixels) and a stride of half the side length.

Decision: for each image, the signs are replaced with those of B random identifiers without further inversion,
p = (1 + #{T_b >= T}) / (B + 1), and the image is declared inpainted when p <= alpha.

Localization: when the image is declared inpainted, a window with the smallest side length slides one cell at a
time, and the cells at the centers of the windows with Z_W > tau form the estimated region, where tau is the
(1 - alpha) quantile of the standard normal distribution.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm

SIDES = (4, 6, 8, 12, 16)          # window side lengths in latent cells
N_NULL = 9999                      # number of random identifiers B
GRID = 64                          # latent cells per side
CELL = 8                           # pixels per latent cell
_FINE_SIDE = 4                     # localization window, 32 pixels


def scan_windows(sides: Sequence[int] = SIDES, stride: float = 0.5) -> List[Tuple[int, np.ndarray]]:
    """Window positions for each side length. The last position is always aligned with the border."""
    out = []
    for w in sides:
        st = max(1, int(round(w * stride)))
        pos = list(range(0, GRID - w + 1, st))
        if pos[-1] != GRID - w:
            pos.append(GRID - w)
        out.append((w, np.array(pos)))
    return out


WINDOWS = scan_windows()


def _csum(a: np.ndarray) -> np.ndarray:
    c = np.zeros((a.shape[0], GRID + 1, GRID + 1), np.float64)
    c[:, 1:, 1:] = a.cumsum(1).cumsum(2)
    return c


def _wsum(c: np.ndarray, w: int, pos: np.ndarray) -> np.ndarray:
    y, x = pos[:, None], pos[None, :]
    return c[:, y + w, x + w] - c[:, y, x + w] - c[:, y + w, x] + c[:, y, x]


def _zwin(cu: np.ndarray, cd: np.ndarray, w: int, pos: np.ndarray) -> np.ndarray:
    return _wsum(cu, w, pos) / np.sqrt(_wsum(cd, w, pos) + 1e-12)


def correlation_maps(signs: np.ndarray, zhat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-cell numerator sum_c s*zhat and denominator sum_c zhat^2, each of shape (64, 64)."""
    z = zhat.astype(np.float32)
    return (signs.astype(np.float32) * z).sum(0), (z * z).sum(0)


def scan_statistic(signs: np.ndarray, zhat: np.ndarray, windows=WINDOWS) -> float:
    """T = max over all windows of Z_W."""
    u, d = correlation_maps(signs, zhat)
    cu, cd = _csum(u[None]), _csum(d[None])
    return float(max(_zwin(cu, cd, w, p).max() for w, p in windows))


def null_statistics(zhat: np.ndarray, n: int = N_NULL, seed: int = 0, windows=WINDOWS,
                    batch: int = 1000) -> np.ndarray:
    """Scan statistics of the same zhat with the signs of n random identifiers, i.e. samples of T under H0."""
    rng = np.random.default_rng(seed)
    z = zhat.astype(np.float32)
    d = (z * z).sum(0)
    cd = np.zeros((GRID + 1, GRID + 1), np.float64)
    cd[1:, 1:] = d.cumsum(0).cumsum(1)
    geo = []                                            # the denominators depend only on zhat
    for w, p in windows:
        y, x = p[:, None], p[None, :]
        den = np.sqrt(cd[y + w, x + w] - cd[y, x + w] - cd[y + w, x] + cd[y, x] + 1e-12).astype(np.float32)
        geo.append((w, y, x, 1.0 / den))
    out = []
    for b0 in range(0, n, batch):
        b = min(batch, n - b0)
        bits = rng.integers(0, 2, size=(b,) + z.shape, dtype=np.int8)
        u = np.einsum("bchw,chw->bhw", bits, 2 * z) - z.sum(0)[None]       # sum_c (2*bits - 1) * zhat
        c = np.zeros((b, GRID + 1, GRID + 1), np.float32)
        c[:, 1:, 1:] = u.cumsum(1).cumsum(2)
        m = np.full(b, -np.inf, np.float32)
        for w, y, x, inv in geo:
            v = (c[:, y + w, x + w] - c[:, y, x + w] - c[:, y + w, x] + c[:, y, x]) * inv
            m = np.maximum(m, v.reshape(b, -1).max(1))
        out.append(m)
    return np.concatenate(out)


def fine_map(signs: np.ndarray, zhat: np.ndarray) -> np.ndarray:
    """Z_W of the 32-pixel window at every position (stride of one cell), assigned to the 2x2 cells at the
    center of the window; each cell keeps the largest value. Border cells copy their inner neighbors. (64, 64)."""
    u, d = correlation_maps(signs, zhat)
    w, pos = _FINE_SIDE, np.arange(0, GRID - _FINE_SIDE + 1)
    z = _zwin(_csum(u[None]), _csum(d[None]), w, pos)[0]
    n = len(pos)
    m = np.full((GRID, GRID), -np.inf)
    for dy in (1, 2):
        for dx in (1, 2):
            m[dy:dy + n, dx:dx + n] = np.maximum(m[dy:dy + n, dx:dx + n], z)
    m[0, :] = np.maximum(m[0, :], m[1, :])
    m[-1, :] = np.maximum(m[-1, :], m[-2, :])
    m[:, 0] = np.maximum(m[:, 0], m[:, 1])
    m[:, -1] = np.maximum(m[:, -1], m[:, -2])
    return m


@dataclass
class Detection:
    T: float                    # scan statistic
    p: float                    # p-value from random identifiers
    detected: bool              # p <= alpha
    cells: np.ndarray           # (64, 64) bool, localized latent cells (all False when not detected)

    @property
    def mask(self) -> np.ndarray:
        """Localized region in pixels, (512, 512) bool."""
        return np.kron(self.cells, np.ones((CELL, CELL), bool))


def detect(zhat: np.ndarray, signs: np.ndarray, alpha: float = 1e-3, n_null: int = N_NULL, seed: int = 0,
           tau: Optional[float] = None) -> Detection:
    """MSD on one image. zhat: (4, 64, 64) estimate of the initial noise; signs: (4, 64, 64) watermark signs.

    Under H0 the decision is a valid test at level alpha for any image, since the p-value is computed from the
    random identifiers on the same zhat. n_null must satisfy alpha * (n_null + 1) >= 1.
    """
    if alpha * (n_null + 1) < 1:
        raise ValueError("n_null is too small for alpha: need alpha * (n_null + 1) >= 1")
    T = scan_statistic(signs, zhat)
    null = null_statistics(zhat, n_null, seed)
    p = float((1 + (null >= T).sum()) / (n_null + 1))
    detected = p <= alpha
    if detected:
        cells = fine_map(signs, zhat) > (norm.isf(alpha) if tau is None else tau)
    else:
        cells = np.zeros((GRID, GRID), bool)
    return Detection(T=T, p=p, detected=bool(detected), cells=cells)
