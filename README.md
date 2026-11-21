# SignScan

**Training-free watermarking for localizing diffusion-inpainted regions under heavy JPEG compression**

Inpainting is a common AI editing function, which realistically regenerates a region of a photograph from a text prompt alone.
Tampering with a photograph therefore no longer requires professional skills, which raises risks such as spreading disinformation and fabricating evidence.
For diffusion-based inpainting, we propose SignScan, a training-free localized watermarking method.
During inpainting, SignScan sets only the signs of the initial noise inside the inpainted region to watermark signs, which are generated from an identifier kept secret by the service provider.
During verification, SignScan inverts the image with a public base model and combines the correlation between the recovered initial noise and the watermark signs over multi-scale windows into one statistic, from which it decides whether the image has been inpainted and localizes the inpainted region.

## Risk cases

A small edit is enough to reverse the meaning of a photograph.

| Risk | Original photograph | After inpainting | After sharing (JPEG-10) |
| --- | :---: | :---: | :---: |
| **Insurance fraud**<br>An intact car gets<br>a crushed front. | <img src="assets/scenarios/car_original.jpg" width="190"> | <img src="assets/scenarios/car_edited.jpg" width="190"> | <img src="assets/scenarios/car_shared.jpg" width="190"> |
| **Disinformation**<br>An apartment block<br>is on fire. | <img src="assets/scenarios/fire_original.jpg" width="190"> | <img src="assets/scenarios/fire_edited.jpg" width="190"> | <img src="assets/scenarios/fire_shared.jpg" width="190"> |
| **Forged evidence**<br>A man appears at<br>a shop door on a<br>security camera. | <img src="assets/scenarios/person_original.jpg" width="190"> | <img src="assets/scenarios/person_edited.jpg" width="190"> | <img src="assets/scenarios/person_shared.jpg" width="190"> |
| **Refund fraud**<br>A new phone gets<br>a cracked screen. | <img src="assets/scenarios/phone_original.jpg" width="190"> | <img src="assets/scenarios/phone_edited.jpg" width="190"> | <img src="assets/scenarios/phone_shared.jpg" width="190"> |

In each case the edit covers only a small part of the image, and the rest of the photograph stays real, so a verifier needs to show where the edit lies instead of labeling the whole image as AI-generated.
Online sharing compresses the images, as in the last column with JPEG at quality factor 10, which further hides the traces of the edit and makes the edited content harder to tell apart from the real content.

## How it works

![Framework of SignScan](assets/framework.png)

The top row shows the overall flow from inpainting by the service provider to verification, and the lower boxes expand the inpainting module SEI and the detection module MSD.

1. **Embedding (SEI, sign-embedded inpainting).** The service provider generates watermark signs from a secret identifier $K$ and sets the signs of the initial noise inside the inpainted region to those watermark signs, while the magnitudes stay unchanged. The initial noise still follows the standard Gaussian distribution, and the inpainted region is pasted back onto the original photograph.
2. **Inversion.** The verifier recovers an estimate of the initial noise from the received image by DDIM inversion with a public base model.
3. **Detection (MSD, multi-scale scan detection).** In square windows of 32 to 128 pixels, MSD accumulates the correlation between the recovered noise and the watermark signs and takes the maximum over all windows. A $p$-value is computed from 9999 random identifiers on the same image, the image is declared inpainted when $p \le \alpha$, and the inpainted region is localized with 32-pixel windows.

At a false positive rate of $10^{-3}$, SignScan detects 94.8% of the inpainted images after JPEG compression with quality factor 10, which is 34 percentage points above the best baseline.

## Installation

Python 3.8 with the package versions in `requirements.txt` was used for the paper. Install PyTorch for your CUDA version first, then

```bash
pip install -r requirements.txt
```

The models are downloaded from Hugging Face on first use.

| Role | Default model |
| --- | --- |
| Inpainting (service provider) | `sd2-community/stable-diffusion-2-inpainting` |
| Inversion (verifier) | `sd2-community/stable-diffusion-2-1-base` |

Stability AI has removed its Stable Diffusion 2 repositories from Hugging Face. The `sd2-community` repositories are mirrors, and their `.bin` weight files have the same SHA-256 hashes as the weights used in the paper. A local directory with the same layout is also accepted. The models are released under the CreativeML Open RAIL++-M License.

## Usage

```python
import torch
import signscan as ss

image = ss.load_image("photo.png")          # center-cropped and resized to 512 x 512
mask = ss.load_mask("mask.png")             # white pixels mark the region to inpaint
key = ss.new_key()                          # secret identifier K, kept by the service provider

# Service provider: inpaint the region with the watermark (SEI)
inpainter = ss.Inpainter()
edited = inpainter.inpaint(image, mask, "a red sports car", key=key, seed=0)
del inpainter
torch.cuda.empty_cache()                    # an 8 GB GPU holds one model at a time

# The image is shared online and compressed
received = ss.jpeg(edited, quality=10)

# Verifier: invert with the public base model and run MSD
inverter = ss.Inverter()
zhat = inverter.invert([received])[0]
result = ss.detect(zhat, ss.key_signs(key), alpha=1e-3)
print(result.detected, result.p)            # image-level decision and p-value
ss.save_image(ss.overlay(received, result.cells), "localized.png")   # localized region in blue
```

- `result.cells` is the localized region on the 64 x 64 latent grid, where each cell covers 8 x 8 pixels, and `result.mask` is the same region at 512 x 512 pixels. Both are empty when the image is not declared inpainted.
- `inpainter.inpaint(..., key=None)` uses the same Gaussian noise without the watermark, which gives an unwatermarked image for comparison.
- The verifier needs $K$, so verification is run by the service provider or by a party that the provider trusts with $K$.
- On an RTX 3090, the inversion takes about 1.8 s per image, and the $p$-value takes about 1 s on the CPU.

## TAG-WM*

TAG-WM* keeps the embedding of [TAG-WM](https://github.com/Suchenl/TAG-WM) (ICCV 2025) and replaces its detection with MSD. The paper uses it to show that the higher detection rate under heavy compression comes from MSD. The embedding calls the official TAG-WM code, which needs `pycryptodome` and a local copy of the repository.

```bash
git clone https://github.com/Suchenl/TAG-WM
git -C TAG-WM checkout 74890e38
```

```python
from signscan.tagwm_star import random_message

tag = ss.TagWMStar("TAG-WM")
message = random_message(seed=1)            # 256-bit TAG-WM message
z_T = tag.initial_noise(message, ss.latent_mask(mask), ss.gaussian_noise(0), seed=1)
raw = inpainter.generate(image, mask, "a red sports car", [z_T])[0]
edited = ss.paste_back(image, raw, mask)
# ...
result = ss.detect(inverter.invert([ss.jpeg(edited, 10)])[0], tag.signs(message))
```

TAG-WM derives its shuffle permutation and encryption key with the CUDA random number generator. When the embedding and the verification run on different machines, save them once with `tag.save_secrets("tagwm_secrets.npz")` and load them on both sides with `ss.TagWMStar("TAG-WM", secrets="tagwm_secrets.npz")`.

## Files

| File | Content |
| --- | --- |
| `signscan/embed.py` | Watermark signs from $K$, latent mask, watermarked initial noise, paste-back |
| `signscan/diffusion.py` | DDIM sampling and inversion; `Inpainter` and `Inverter` |
| `signscan/detect.py` | MSD: window statistic, multi-scale scan, $p$-value, localization |
| `signscan/tagwm_star.py` | TAG-WM* |
| `signscan/utils.py` | Image input and output, JPEG compression, overlay |

## Citation

The paper is under review, and the citation will be added after publication.

## License

The code is released under the [MIT License](LICENSE). The Stable Diffusion 2 models and the TAG-WM code are covered by their own licenses.
