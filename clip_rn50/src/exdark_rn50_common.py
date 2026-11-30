#!/usr/bin/env python3
"""Shared CLIP RN50 utilities for the team's ExDark evaluation.

The paths and class order intentionally match ``clip_vitb16/exdark_common.py``.
Set ``EXDARK_PROJECT_ROOT`` when the processed ExDark data lives outside
``~/cse598_vlm_project``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(
    os.environ.get("EXDARK_PROJECT_ROOT", str(Path.home() / "cse598_vlm_project"))
)

METADATA_DIR = PROJECT_ROOT / "data/exdark/processed/metadata"
IMAGE_CSV = METADATA_DIR / "exdark_images.csv"
OBJECT_CSV = METADATA_DIR / "exdark_objects.csv"
CROPPED_MASK_DIR = PROJECT_ROOT / "data/exdark/processed/masks_clip224"

DEFAULT_OUTPUT_DIR = REPO_ROOT / "clip_rn50/results/exdark/attribution/full"
DEFAULT_FULL_MANIFEST = (
    REPO_ROOT / "results/clip_vitb16/exdark_context/context_ablation.csv"
)
DEFAULT_DELETION_MANIFEST = (
    REPO_ROOT / "llava/exdark_deletion/deletion_long.csv"
)

MODEL_NAME = "RN50-quickgelu"
PRETRAINED = "openai"
IMAGE_SIZE = 224
MAP_GRID = 14
PATCH_SIZE = IMAGE_SIZE // MAP_GRID
LOGIT_SCALE = 100.0

CLASS_NAMES = [
    "Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
    "Chair", "Cup", "Dog", "Motorbike", "People", "Table",
]
CLASS_TO_IDX = {name: index for index, name in enumerate(CLASS_NAMES)}

PROMPT_MAP = {
    "Bicycle": "a photo of a bicycle",
    "Boat": "a photo of a boat",
    "Bottle": "a photo of a bottle",
    "Bus": "a photo of a bus",
    "Car": "a photo of a car",
    "Cat": "a photo of a cat",
    "Chair": "a photo of a chair",
    "Cup": "a photo of a cup",
    "Dog": "a photo of a dog",
    "Motorbike": "a photo of a motorbike",
    "People": "a photo of people",
    "Table": "a photo of a table",
}

ENSEMBLE_TEMPLATES = [
    "a photo of a {}.",
    "a photograph of a {}.",
    "an image of a {}.",
    "a close-up photo of a {}.",
    "a natural image containing a {}.",
]


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(device: torch.device):
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device
    )
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if not hasattr(model.visual, "layer4"):
        raise TypeError("Expected an RN50 visual encoder with visual.layer4")
    return model, tokenizer, preprocess


@torch.no_grad()
def encode_text(model, tokenizer, device: torch.device, prompts: str = "single"):
    def encode(texts: list[str]) -> torch.Tensor:
        tokens = tokenizer(texts).to(device)
        features = model.encode_text(tokens)
        return features / features.norm(dim=-1, keepdim=True)

    if prompts == "single":
        return encode([PROMPT_MAP[name] for name in CLASS_NAMES])
    if prompts == "ensemble":
        per_class = []
        for class_name in CLASS_NAMES:
            features = encode(
                [template.format(class_name.lower()) for template in ENSEMBLE_TEMPLATES]
            ).mean(dim=0)
            per_class.append(features / features.norm())
        return torch.stack(per_class)
    raise ValueError(f"Unknown prompt setting: {prompts}")


def load_rgb(path: str | Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def preprocess_batch(preprocess, images: list[Image.Image], device: torch.device):
    return torch.stack([preprocess(image) for image in images]).to(device)


@torch.no_grad()
def class_logits(model, text_features: torch.Tensor, pixel_values: torch.Tensor):
    image_features = model.encode_image(pixel_values)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    return LOGIT_SCALE * image_features @ text_features.T


class LayerCapture:
    """Capture the RN50 layer4 tensor while retaining its autograd graph."""

    def __init__(self, layer: torch.nn.Module):
        self.activation: torch.Tensor | None = None
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, _module, _inputs, output):
        if not isinstance(output, torch.Tensor):
            raise TypeError("RN50 layer4 did not return a tensor")
        self.activation = output

    def close(self):
        self._handle.remove()


def _cam_from_gradient(activation: torch.Tensor, gradient: torch.Tensor):
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = F.interpolate(
        cam,
        size=(MAP_GRID, MAP_GRID),
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    maximum = cam.flatten(1).amax(dim=1).view(-1, 1, 1)
    return cam / maximum.clamp_min(1e-12)


def forward_with_gradcam(
    model,
    text_features: torch.Tensor,
    pixel_values: torch.Tensor,
    pred_or_none: torch.Tensor | None = None,
):
    """Return logits plus predicted-class and target-ready Grad-CAM state.

    The caller supplies target indices to :func:`two_class_gradcams` using the
    returned activation and logits. ``pred_or_none`` exists only to make the
    call site explicit; predictions always come from the current logits.
    """
    del pred_or_none
    pixel_values = pixel_values.detach().requires_grad_(True)
    image_features = model.encode_image(pixel_values)
    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
    logits = LOGIT_SCALE * image_features @ text_features.T
    return logits


def two_class_gradcams(
    logits: torch.Tensor,
    activation: torch.Tensor,
    predicted_indices: torch.Tensor,
    target_indices: torch.Tensor,
):
    pred_score = logits.gather(1, predicted_indices[:, None]).sum()
    pred_grad = torch.autograd.grad(pred_score, activation, retain_graph=True)[0]
    target_score = logits.gather(1, target_indices[:, None]).sum()
    target_grad = torch.autograd.grad(target_score, activation)[0]
    pred_cam = _cam_from_gradient(activation.detach(), pred_grad)
    target_cam = _cam_from_gradient(activation.detach(), target_grad)
    return pred_cam.detach().cpu().numpy(), target_cam.detach().cpu().numpy()


def upsample_maps(maps: np.ndarray) -> np.ndarray:
    tensor = torch.as_tensor(maps, dtype=torch.float32)[:, None]
    return (
        F.interpolate(
            tensor,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )[:, 0]
        .clamp(min=0)
        .numpy()
    )


def oal_stats(heatmap: np.ndarray, soft_mask: np.ndarray):
    area = float(soft_mask.mean())
    total = float(heatmap.sum())
    if area <= 0 or total <= 0:
        return float("nan"), area, float("nan")
    inside = float((heatmap * soft_mask).sum()) / total
    return inside, area, inside / area
