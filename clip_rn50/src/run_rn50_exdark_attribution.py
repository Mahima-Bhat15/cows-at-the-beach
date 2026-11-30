#!/usr/bin/env python3
"""Run CLIP RN50 classification and Grad-CAM on the shared ExDark split."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import exdark_rn50_common as C


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=C.DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=C.DEFAULT_FULL_MANIFEST)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--prompts", choices=["single", "ensemble"], default="single")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = C.get_device()

    if not C.IMAGE_CSV.is_file():
        raise FileNotFoundError(
            f"Missing {C.IMAGE_CSV}. Set EXDARK_PROJECT_ROOT to Sahana's "
            "processed ExDark project directory."
        )

    frame = pd.read_csv(C.IMAGE_CSV)
    frame = frame[frame["split"] == "Testing"].copy()
    if args.manifest and args.manifest.is_file():
        manifest = pd.read_csv(args.manifest)
        name_column = "image_name" if "image_name" in manifest else "iid"
        ordered_names = manifest[name_column].drop_duplicates().astype(str).tolist()
        by_name = frame.set_index("image_name", drop=False)
        missing = [name for name in ordered_names if name not in by_name.index]
        if missing:
            raise RuntimeError(f"Manifest contains {len(missing)} missing images")
        frame = by_name.loc[ordered_names].reset_index(drop=True)
    else:
        frame = frame.reset_index(drop=True)
    if args.limit:
        frame = frame.head(args.limit).copy()

    print(f"Device: {device} | images: {len(frame)} | prompts: {args.prompts}")
    model, tokenizer, preprocess = C.load_model(device)
    text_features = C.encode_text(model, tokenizer, device, args.prompts)
    capture = C.LayerCapture(model.visual.layer4)

    logits_all, pred_all, target_all = [], [], []
    pred_maps, target_maps = [], []
    started = time.perf_counter()
    try:
        for start in tqdm(range(0, len(frame), args.batch_size), desc="RN50 ExDark"):
            batch = frame.iloc[start : start + args.batch_size]
            pixels = C.preprocess_batch(
                preprocess,
                [C.load_rgb(path) for path in batch["image_path"]],
                device,
            ).requires_grad_(True)
            capture.activation = None
            logits = C.forward_with_gradcam(model, text_features, pixels)
            if capture.activation is None:
                raise RuntimeError("Grad-CAM did not capture RN50 layer4")

            predicted = logits.argmax(dim=1)
            target = torch.tensor(
                [C.CLASS_TO_IDX[name] for name in batch["class_name"]],
                dtype=torch.long,
                device=device,
            )
            pred_cam, target_cam = C.two_class_gradcams(
                logits, capture.activation, predicted, target
            )
            logits_all.append(logits.detach().cpu().numpy())
            pred_all.append(predicted.cpu().numpy())
            target_all.append(target.cpu().numpy())
            pred_maps.append(pred_cam.astype(np.float32))
            target_maps.append(target_cam.astype(np.float32))
    finally:
        capture.close()

    logits_np = np.concatenate(logits_all)
    pred_np = np.concatenate(pred_all)
    target_np = np.concatenate(target_all)
    np.savez_compressed(
        args.output_dir / "maps.npz",
        image_id=frame["image_id"].astype(str).to_numpy(dtype=str),
        image_name=frame["image_name"].astype(str).to_numpy(dtype=str),
        pred_idx=pred_np,
        target_idx=target_np,
        logits=logits_np,
        gradcam_RN50__pred=np.concatenate(pred_maps),
        gradcam_RN50__target=np.concatenate(target_maps),
    )

    predictions = pd.DataFrame(
        {
            "image_name": frame["image_name"].astype(str),
            "image_id": frame["image_id"].astype(str),
            "ground_truth": [C.CLASS_NAMES[index] for index in target_np],
            "prediction": [C.CLASS_NAMES[index] for index in pred_np],
        }
    )
    predictions["correct"] = predictions["ground_truth"] == predictions["prediction"]
    probabilities = torch.softmax(torch.from_numpy(logits_np).float(), dim=1).numpy()
    predictions["confidence"] = probabilities[np.arange(len(pred_np)), pred_np]
    predictions.to_csv(args.output_dir / "run_predictions.csv", index=False)
    pd.DataFrame(
        [{"split": "Testing", "n": len(predictions),
          "accuracy": float(predictions["correct"].mean())}]
    ).to_csv(args.output_dir / "accuracy.csv", index=False)

    metadata = {
        "model": C.MODEL_NAME,
        "pretrained": C.PRETRAINED,
        "n_images": len(frame),
        "accuracy": float(predictions["correct"].mean()),
        "prompts": args.prompts,
        "gradcam_layer": "visual.layer4",
        "saved_map_grid": f"{C.MAP_GRID}x{C.MAP_GRID}",
        "manifest": str(args.manifest) if args.manifest else None,
        "seconds": round(time.perf_counter() - started, 1),
    }
    (args.output_dir / "run_meta.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
