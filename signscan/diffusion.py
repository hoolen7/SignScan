"""DDIM sampling and inversion with Stable Diffusion 2 at 512x512 pixels (latents of shape 4x64x64).

The inpainting model generates the watermarked region from the initial noise, and the public base model
inverts a received image back to an estimate of the initial noise. Both use 50 DDIM steps, and sampling uses
classifier-free guidance with a scale of 7.5, which are the settings of the paper.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .utils import as_array, as_mask

SCALE_FACTOR = 0.18215            # VAE latent scaling of Stable Diffusion
STEPS = 50
GUIDANCE = 7.5
SIZE = 512
LATENT_SHAPE = (4, SIZE // 8, SIZE // 8)

# Scaled linear beta schedule of Stable Diffusion, with set_alpha_to_one=False and steps_offset=1.
_BETAS = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
ALPHAS_CUMPROD = torch.cumprod(1 - _BETAS, 0)
_FINAL_ALPHA_CUMPROD = ALPHAS_CUMPROD[0]


def _schedule(steps: int):
    ratio = 1000 // steps
    return ratio, (np.arange(0, steps) * ratio)[::-1] + 1          # 981, 961, ..., 1 for 50 steps


def _alpha_prev(t: int, ratio: int):
    return ALPHAS_CUMPROD[t - ratio] if t - ratio >= 0 else _FINAL_ALPHA_CUMPROD


@torch.no_grad()
def ddim_sample(unet, z_T, cond, uncond, extra=None, steps: int = STEPS, guidance: float = GUIDANCE):
    """Deterministic DDIM sampling (eta = 0) with classifier-free guidance.

    z_T: (B, 4, 64, 64); cond, uncond: (1, 77, D) text embeddings; extra: (B, 5, 64, 64) inpainting
    conditions (downsampled mask and latent of the masked image) or None.
    """
    ratio, timesteps = _schedule(steps)
    device, dtype = z_T.device, unet.dtype
    x = z_T.float()
    b = x.shape[0]
    emb = torch.cat([uncond.expand(b, -1, -1), cond.expand(b, -1, -1)])
    for t in timesteps:
        xin = torch.cat([x, x]).to(dtype)
        if extra is not None:
            xin = torch.cat([xin, torch.cat([extra, extra]).to(dtype)], 1)
        eps = unet(xin, torch.tensor(int(t), device=device), encoder_hidden_states=emb).sample.float()
        eps_u, eps_c = eps.chunk(2)
        eps = eps_u + guidance * (eps_c - eps_u)
        a_t, a_p = float(ALPHAS_CUMPROD[int(t)]), float(_alpha_prev(int(t), ratio))
        x = (a_p / a_t) ** 0.5 * (x - (1 - a_t) ** 0.5 * eps) + (1 - a_p) ** 0.5 * eps
    return x


@torch.no_grad()
def ddim_invert(unet, z_0, empty, steps: int = STEPS):
    """DDIM inversion with the empty prompt and no guidance, which maps a clean latent back to the initial noise."""
    ratio, timesteps = _schedule(steps)
    device, dtype = z_0.device, unet.dtype
    x = z_0.float()
    emb = empty.expand(x.shape[0], -1, -1)
    for t in timesteps[::-1]:
        eps = unet(x.to(dtype), torch.tensor(int(t), device=device), encoder_hidden_states=emb).sample.float()
        a_c, a_n = float(_alpha_prev(int(t), ratio)), float(ALPHAS_CUMPROD[int(t)])
        x = (a_n / a_c) ** 0.5 * (x - (1 - a_c) ** 0.5 * eps) + (1 - a_n) ** 0.5 * eps
    return x


def _to_tensor(image: np.ndarray, device) -> torch.Tensor:
    return torch.from_numpy(image.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None].to(device)


def _to_uint8(x: torch.Tensor) -> np.ndarray:
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


class _StableDiffusion:
    """Tokenizer, text encoder, UNet and VAE loaded from a Hugging Face model ID or a local directory."""

    def __init__(self, model: str, device: str, dtype, keep_text_encoder: bool = True):
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        self.device, self.dtype = device, dtype
        self.tokenizer = CLIPTokenizer.from_pretrained(model, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(model, subfolder="text_encoder", torch_dtype=dtype).to(device)
        self.empty = self.embed("")
        if not keep_text_encoder:
            del self.text_encoder
            self.text_encoder = None
            torch.cuda.empty_cache()
        self.unet = UNet2DConditionModel.from_pretrained(model, subfolder="unet", torch_dtype=dtype).to(device)
        self.vae = AutoencoderKL.from_pretrained(model, subfolder="vae", torch_dtype=dtype).to(device)

    @torch.no_grad()
    def embed(self, text: str) -> torch.Tensor:
        ids = self.tokenizer([text], padding="max_length", max_length=self.tokenizer.model_max_length,
                             truncation=True, return_tensors="pt").input_ids.to(self.device)
        return self.text_encoder(ids)[0]

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.vae.encode(x.to(self.dtype)).latent_dist.mode().float() * SCALE_FACTOR

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode((z / SCALE_FACTOR).to(self.dtype)).sample.float()


class Inpainter:
    """Service provider side: Stable Diffusion 2 inpainting with sign-embedded inpainting (SEI)."""

    def __init__(self, model: str = "sd2-community/stable-diffusion-2-inpainting", device: str = "cuda",
                 dtype=torch.float16):
        self.sd = _StableDiffusion(model, device, dtype)
        if self.sd.unet.config.in_channels != 9:
            raise ValueError(f"{model} is not an inpainting model (UNet input channels = {self.sd.unet.config.in_channels})")

    @torch.no_grad()
    def generate(self, image, mask, prompt: str, initial_noises: Sequence[np.ndarray],
                 negative_prompt: str = "") -> List[np.ndarray]:
        """Run the inpainting model from the given initial noises and return its raw outputs (no paste-back).

        image: 512x512 RGB; mask: 512x512, True inside the region to inpaint; initial_noises: arrays of shape
        (4, 64, 64). The paper uses the empty prompt as the unconditional branch, i.e. negative_prompt="".
        """
        sd = self.sd
        image, mask = as_array(image), as_mask(mask)
        x = _to_tensor(image, sd.device)
        m = torch.from_numpy(mask.astype(np.float32))[None, None].to(sd.device)
        extra = torch.cat([F.interpolate(m, size=LATENT_SHAPE[1:], mode="nearest"), sd.encode(x * (1 - m))], 1)
        cond, uncond = sd.embed(prompt), sd.embed(negative_prompt)
        z_T = torch.from_numpy(np.stack([np.asarray(n, np.float32) for n in initial_noises])).to(sd.device)
        z_0 = ddim_sample(sd.unet, z_T, cond, uncond, extra.expand(len(z_T), -1, -1, -1))
        return list(_to_uint8(sd.decode(z_0)))

    def inpaint(self, image, mask, prompt: str, key: Optional[str] = None, seed: int = 0,
                negative_prompt: str = "") -> np.ndarray:
        """Inpaint the masked region and paste it back onto the original image.

        With a key, the initial noise inside the region carries the watermark signs generated from the key (SEI).
        Without a key, the same Gaussian noise is used unchanged, which gives an unwatermarked image for comparison.
        """
        from .embed import gaussian_noise, key_signs, latent_mask, paste_back, watermark_noise

        image, mask = as_array(image), as_mask(mask)
        noise = gaussian_noise(seed)
        if key is not None:
            noise = watermark_noise(key_signs(key), latent_mask(mask), noise)
        raw = self.generate(image, mask, prompt, [noise], negative_prompt)[0]
        return paste_back(image, raw, mask)


class Inverter:
    """Verifier side: recovers an estimate of the initial noise with the public base model (Stable Diffusion 2.1 base)."""

    def __init__(self, model: str = "sd2-community/stable-diffusion-2-1-base", device: str = "cuda",
                 dtype=torch.float16):
        self.sd = _StableDiffusion(model, device, dtype, keep_text_encoder=False)

    @torch.no_grad()
    def invert(self, images, batch_size: int = 4) -> np.ndarray:
        """images: a list of 512x512 RGB images. Returns the estimates of the initial noise, shape (N, 4, 64, 64)."""
        sd = self.sd
        arrays = [as_array(a) for a in images]
        out = []
        for k in range(0, len(arrays), batch_size):
            x = torch.cat([_to_tensor(a, sd.device) for a in arrays[k:k + batch_size]])
            out.append(ddim_invert(sd.unet, sd.encode(x), sd.empty).cpu().numpy())
        return np.concatenate(out).astype(np.float32)
