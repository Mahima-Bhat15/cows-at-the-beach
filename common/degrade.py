"""degrade.py - shared degradations for RQ2 (CSE598 Group 11). Deterministic: no RNG, so every model sees identical images.

  darken(img, level): multiply pixel values by 0.5 / 0.25 / 0.10 for level 1 / 2 / 3  (mean brightness 50% / 25% / 10% of clean)
  blur(img, level):   Gaussian blur, sigma = 1% / 2% / 4% of the image's longest side for level 1 / 2 / 3
                      (a fixed fraction of the image, so it means the same thing whatever size a model resizes to;
                       about 2 / 4.5 / 9 px at 224 px and 3.4 / 6.7 / 13 px at 336 px)

Apply to the ORIGINAL full-resolution image BEFORE the model's own resize/crop. Geometry never changes, so the
ImageNet-9 fg_mask stays valid.

    from degrade import CONDS, degrade
    img_shifted = degrade(Image.open(path).convert("RGB"), "dark_2")
"""
import numpy as np
from PIL import Image, ImageFilter

DARK_FACTORS = {1: 0.50, 2: 0.25, 3: 0.10}
BLUR_FRAC = {1: 0.01, 2: 0.02, 3: 0.04}
CONDS = ["clean", "dark_1", "dark_2", "dark_3", "blur_1", "blur_2", "blur_3"]

def darken(img, level):
    a = np.asarray(img.convert("RGB"), np.float32) * DARK_FACTORS[level]
    return Image.fromarray(np.clip(a.round(), 0, 255).astype(np.uint8))

def blur(img, level):
    img = img.convert("RGB")
    return img.filter(ImageFilter.GaussianBlur(radius=BLUR_FRAC[level] * max(img.size)))

def degrade(img, cond):
    if cond == "clean": return img.convert("RGB")
    kind, level = cond.split("_")
    return (darken if kind == "dark" else blur)(img, int(level))
