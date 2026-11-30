#!/usr/bin/env python3
"""RN50 Grad-CAM deletion test on the team's exact shared 600 images."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

import exdark_rn50_common as C


def gaussian_blur(tensor, sigma=8.0):
    kernel_size = int(6 * sigma) | 1
    axis = torch.arange(kernel_size, device=tensor.device, dtype=tensor.dtype)
    axis = axis - kernel_size // 2
    kernel = torch.exp(-(axis**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    channels = tensor.shape[1]
    padded = F.pad(tensor, (kernel_size // 2,) * 4, mode="reflect")
    padded = F.conv2d(
        padded,
        kernel.view(1, 1, 1, kernel_size).expand(channels, 1, 1, kernel_size),
        groups=channels,
    )
    return F.conv2d(
        padded,
        kernel.view(1, 1, kernel_size, 1).expand(channels, 1, kernel_size, 1),
        groups=channels,
    )


def patch_mask(order: torch.Tensor, count: int):
    batch = order.shape[0]
    mask = torch.zeros(batch, C.MAP_GRID * C.MAP_GRID, device=order.device)
    mask.scatter_(1, order[:, :count], 1.0)
    mask = mask.view(batch, 1, C.MAP_GRID, C.MAP_GRID)
    return mask.repeat_interleave(C.PATCH_SIZE, 2).repeat_interleave(C.PATCH_SIZE, 3)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=C.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=C.DEFAULT_DELETION_MANIFEST)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.05, 0.10, 0.20, 0.40])
    parser.add_argument("--random-seeds", type=int, default=5)
    parser.add_argument("--prompts", choices=["single", "ensemble"], default="single")
    parser.add_argument("--fill", choices=["blur", "mean"], default="blur")
    return parser.parse_args()


def main():
    args = parse_args()
    device = C.get_device()
    maps = np.load(args.run_dir / "maps.npz", allow_pickle=True)
    all_names = maps["image_name"].astype(str)

    if not args.manifest.is_file():
        raise FileNotFoundError(
            f"Shared deletion manifest source not found: {args.manifest}"
        )
    manifest = pd.read_csv(args.manifest)
    name_column = "image_name" if "image_name" in manifest else "iid"
    shared_names = manifest[name_column].drop_duplicates().astype(str).tolist()
    if len(shared_names) != 600:
        raise RuntimeError(
            f"Expected the shared 600-image deletion set, found {len(shared_names)}"
        )
    position = {name: index for index, name in enumerate(all_names)}
    missing = [name for name in shared_names if name not in position]
    if missing:
        raise RuntimeError(f"RN50 maps are missing {len(missing)} deletion images")
    selected = np.array([position[name] for name in shared_names])

    metadata = pd.read_csv(C.IMAGE_CSV).set_index("image_name")
    model, tokenizer, preprocess = C.load_model(device)
    text_features = C.encode_text(model, tokenizer, device, args.prompts)
    class_indices = maps["pred_idx"][selected]
    attribution = maps["gradcam_RN50__pred"][selected]
    correct = maps["pred_idx"][selected] == maps["target_idx"][selected]
    rows = []
    torch.manual_seed(0)

    for start in tqdm(range(0, len(selected), args.batch_size), desc="RN50 deletion"):
        stop = min(start + args.batch_size, len(selected))
        names = shared_names[start:stop]
        pixels = C.preprocess_batch(
            preprocess,
            [C.load_rgb(metadata.loc[name, "image_path"]) for name in names],
            device,
        )
        fill = (
            gaussian_blur(pixels)
            if args.fill == "blur"
            else pixels.mean(dim=(2, 3), keepdim=True).expand_as(pixels)
        )
        indices = torch.as_tensor(class_indices[start:stop], device=device).long()

        def score(input_tensor):
            logits = C.class_logits(model, text_features, input_tensor)
            selected_logits = logits.gather(1, indices[:, None])[:, 0]
            selected_probs = torch.softmax(logits, dim=1).gather(1, indices[:, None])[:, 0]
            return selected_logits.cpu().numpy(), selected_probs.cpu().numpy()

        base_logits, base_probs = score(pixels)
        map_tensor = torch.as_tensor(attribution[start:stop], device=device)
        map_tensor = map_tensor + 1e-9 * torch.rand_like(map_tensor)
        order = map_tensor.flatten(1).argsort(dim=1, descending=True)
        orders = {"gradcam_RN50": order}
        generator = torch.Generator(device="cpu").manual_seed(1234 + start)
        for random_index in range(args.random_seeds):
            orders[f"random_s{random_index}"] = torch.stack(
                [
                    torch.randperm(C.MAP_GRID * C.MAP_GRID, generator=generator)
                    for _ in names
                ]
            ).to(device)

        for method_seed, ranked in orders.items():
            for fraction in args.fractions:
                count = max(1, int(round(fraction * C.MAP_GRID * C.MAP_GRID)))
                mask = patch_mask(ranked, count)
                logits, probs = score(pixels * (1 - mask) + fill * mask)
                for row_index, name in enumerate(names):
                    rows.append(
                        {
                            "image_name": name,
                            "correct": bool(correct[start + row_index]),
                            "method": "random" if method_seed.startswith("random") else method_seed,
                            "seed": method_seed,
                            "fraction": fraction,
                            "logit_drop": float(base_logits[row_index] - logits[row_index]),
                            "prob_drop": float(base_probs[row_index] - probs[row_index]),
                        }
                    )

    raw = pd.DataFrame(rows)
    output_dir = args.run_dir / (
        "deletion" if args.fill == "blur" else f"deletion_{args.fill}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(output_dir / "deletion_long_raw.csv", index=False)
    per_image = (
        raw.groupby(["image_name", "correct", "method", "fraction"], as_index=False)[
            ["logit_drop", "prob_drop"]
        ].mean()
    )
    per_image.to_csv(output_dir / "deletion_long.csv", index=False)

    random = per_image[per_image["method"] == "random"].set_index(
        ["image_name", "fraction"]
    )
    method = per_image[per_image["method"] == "gradcam_RN50"].set_index(
        ["image_name", "fraction"]
    )
    gain = method["logit_drop"] - random.loc[method.index, "logit_drop"]
    summary = pd.DataFrame(
        [
            {
                "method": "gradcam_RN50",
                "mean_logit_drop": method["logit_drop"].mean(),
                "random_mean_logit_drop": random.loc[method.index, "logit_drop"].mean(),
                "mean_gain_over_random": gain.mean(),
                "frac_images_beating_random_at_10pct": float(
                    (gain.xs(0.10, level="fraction") > 0).mean()
                ),
                **{
                    f"gain_at_{fraction:g}": value
                    for fraction, value in gain.groupby(level="fraction").mean().items()
                },
            }
        ]
    )
    summary.to_csv(output_dir / "deletion_summary.csv", index=False)

    curves = per_image.groupby(["method", "fraction"])["logit_drop"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method_name in curves.columns:
        style = (
            {"color": "black", "linestyle": "--", "linewidth": 2}
            if method_name == "random"
            else {"marker": "o"}
        )
        ax.plot(curves.index * 100, curves[method_name], label=method_name, **style)
    ax.set_xlabel("% of 16x16 regions removed")
    ax.set_ylabel("Drop in predicted-class logit")
    ax.set_title(f"Deletion test, CLIP RN50 on ExDark (600 images, fill={args.fill})")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output_dir / "deletion_curves.png", dpi=200)
    plt.close(fig)

    print(summary.round(4).to_string(index=False))
    print(f"Wrote {output_dir}")


if __name__ == "__main__":
    main()
