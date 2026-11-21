"""SignScan: training-free watermarking for localizing diffusion-inpainted regions under heavy JPEG compression."""
from .detect import Detection, detect, fine_map, null_statistics, scan_statistic
from .embed import gaussian_noise, key_signs, latent_mask, new_key, paste_back, watermark_noise
from .utils import jpeg, load_image, load_mask, overlay, save_image


def __getattr__(name):
    # The diffusion models need torch, diffusers and transformers; the detection statistics need only NumPy and SciPy.
    if name in ("Inpainter", "Inverter"):
        from . import diffusion
        return getattr(diffusion, name)
    if name == "TagWMStar":
        from .tagwm_star import TagWMStar
        return TagWMStar
    raise AttributeError(f"module 'signscan' has no attribute {name!r}")


__all__ = ["Inpainter", "Inverter", "TagWMStar", "Detection", "detect", "fine_map", "null_statistics",
           "scan_statistic", "gaussian_noise", "key_signs", "latent_mask", "new_key", "paste_back",
           "watermark_noise", "jpeg", "load_image", "load_mask", "overlay", "save_image"]
