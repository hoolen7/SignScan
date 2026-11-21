"""TAG-WM* : the embedding of TAG-WM with its detection replaced by MSD (the ablation in Table I of the paper).

TAG-WM (Chen et al., ICCV 2025, https://github.com/Suchenl/TAG-WM, MIT License) samples the initial noise
jointly from a 256-bit message and a localization template. For inpainting, the service provider puts the TAG-WM
latent only into the cells of the inpainted region and keeps the Gaussian noise n elsewhere, which is the same
regional embedding as SEI. The verifier regenerates the signs that TAG-WM writes into the latent from the message
and the TAG-WM key, and runs MSD (signscan.detect) with those signs.

The embedding calls the official code, which must be available locally:
    git clone https://github.com/Suchenl/TAG-WM && git -C TAG-WM checkout 74890e38
The official settings are used: three sampling intervals, a center interval ratio of 0.5, the template
arange(16384) % 2, and the shuffle and encryption seed 133563.
"""
from __future__ import annotations

import sys
from typing import Optional

import numpy as np

LATENT_SHAPE = (4, 64, 64)
LATENT_LEN = 4 * 64 * 64
MESSAGE_BITS = 256
OFFICIAL_SEED = 133563


def random_message(seed: int, bits: int = MESSAGE_BITS) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 2, bits).astype(np.uint8)


class TagWMStar:
    """TAG-WM embedding (official code) and the watermark signs used by MSD.

    tagwm_repo: path of the cloned official repository; secrets: optional .npz written by save_secrets. The
    official code derives the shuffle permutation and the ChaCha20 key with the CUDA random number generator,
    so the embedding side and the verification side should share one secrets file when they run on different
    machines.
    """

    def __init__(self, tagwm_repo: str, secrets: Optional[str] = None, device: str = "cuda"):
        import torch

        if tagwm_repo not in sys.path:
            sys.path.insert(0, tagwm_repo)
        from applied_to_sd2.watermark_embedder import WatermarkEmbedder

        self._torch = torch
        self.device = device
        self.embedder = WatermarkEmbedder(wm_len=MESSAGE_BITS, center_interval_ratio=0.5,
                                          shuffle_random_seed=OFFICIAL_SEED, encrypt_random_seed=OFFICIAL_SEED,
                                          tlt_intervals_num=3, optimize_tamper_loc_method=None, device=device)
        if secrets is None:
            g = torch.Generator(device=device)
            g.manual_seed(OFFICIAL_SEED)
            self.perm = torch.randperm(LATENT_LEN, generator=g, device=device).cpu().numpy()   # as in the official shuffle
        else:
            sec = np.load(secrets)
            self.perm = sec["perm"].astype(np.int64)
            self.embedder.key, self.embedder.nonce = bytes(sec["key"]), bytes(sec["nonce"])
            perm = torch.from_numpy(self.perm).to(device)
            inv = torch.empty_like(perm)
            inv[perm] = torch.arange(LATENT_LEN, device=device)
            self.embedder.shuffle = lambda data: data[perm.to(data.device)]
            self.embedder.inverse_shuffle = lambda data: data[inv.to(data.device)]
        self.template = np.arange(LATENT_LEN) % 2

    def save_secrets(self, path: str):
        np.savez(path, perm=self.perm, key=np.frombuffer(self.embedder.key, np.uint8),
                 nonce=np.frombuffer(self.embedder.nonce, np.uint8))

    def latent(self, message: np.ndarray, seed: int) -> np.ndarray:
        """Full TAG-WM latent of shape (4, 64, 64) from the official embedding_wm_tlt.
        The official truncated normal sampling uses the global NumPy generator, which is seeded here."""
        np.random.seed(seed % (2 ** 32))
        wm = self._torch.from_numpy(message.astype(np.int64)).to(self.device)
        z, _ = self.embedder.embedding_wm_tlt(wm, self.template, latent_size=LATENT_SHAPE)
        return z[0].float().cpu().numpy()

    def initial_noise(self, message: np.ndarray, lmask: np.ndarray, noise: np.ndarray, seed: int) -> np.ndarray:
        """Regional TAG-WM: the TAG-WM latent inside the cells of lmask and the Gaussian noise elsewhere."""
        return np.where(lmask[None], self.latent(message, seed), noise).astype(np.float32)

    def signs(self, message: np.ndarray) -> np.ndarray:
        """Signs of the TAG-WM latent, which the verifier obtains from the message and the key without the latent:
        the message is tiled over the latent, encrypted with ChaCha20, mapped to +1 for bit 1 and -1 for bit 0,
        and shuffled with the official permutation."""
        from Crypto.Cipher import ChaCha20

        tiled = np.tile(message.astype(np.uint8), LATENT_LEN // MESSAGE_BITS)
        cipher = ChaCha20.new(key=self.embedder.key, nonce=self.embedder.nonce)
        enc = np.unpackbits(np.frombuffer(cipher.encrypt(np.packbits(tiled).tobytes()), np.uint8))
        return (2 * enc.astype(np.int8) - 1)[self.perm].reshape(LATENT_SHAPE)
