#!/usr/bin/env python
"""
ExDark context ablation for Qwen3-VL-8B (forward passes only), the same five views as
Sahana's context_ablation.py and Kacy's c2_ctx_run.py:
  full | obj_only (outside target boxes blurred) | obj_crop (square crop around target)
  no_target (target boxes blurred) | no_objects (all annotated boxes blurred)

  python context_ablation.py [--exdark_zip ...] [--limit 40]
Output: <out_dir>/context_raw.csv  (same columns as LLaVA's)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from tqdm import tqdm

import qwen_common as qc

REPO = Path(__file__).resolve().parents[1]


def square_crop_box(bx, w, h, margin=0.10):          # same as Sahana's / Kacy's
    x1, y1, x2, y2 = bx[:, 0].min(), bx[:, 1].min(), bx[:, 2].max(), bx[:, 3].max()
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + 2 * margin)
    side = min(side, w, h) if side > min(w, h) else side
    l = int(np.clip(cx - side / 2, 0, max(0, w - side))); t = int(np.clip(cy - side / 2, 0, max(0, h - side)))
    return l, t, int(min(w, l + side)), int(min(h, t + side))


def make_views(img, tb, ab):
    w, h = img.size
    mt = Image.fromarray(qc.box_mask(img.size, tb).astype(np.uint8) * 255)
    ma = Image.fromarray(qc.box_mask(img.size, ab).astype(np.uint8) * 255)
    blur = img.filter(ImageFilter.GaussianBlur(radius=0.036 * max(w, h)))
    return {"full": img,
            "obj_only": Image.composite(img, blur, mt),
            "obj_crop": img.crop(square_crop_box(tb, w, h)),
            "no_target": Image.composite(blur, img, mt),
            "no_objects": Image.composite(blur, img, ma)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_list", default=str(REPO / "llava/results/exdark_test_per_image.csv"))
    ap.add_argument("--exdark_zip", default=None)
    ap.add_argument("--out_dir", default="../results/qwen3vl/exdark_context")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pixels", type=int, default=qc.TARGET_PIXELS)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    raw = out / "context_raw.csv"
    ex = qc.ExDark(args.test_list, args.exdark_zip)
    test = ex.test.head(args.limit) if args.limit else ex.test
    done = qc.done_keys(raw, ["image_name"])
    q = qc.Qwen(qc.EXDARK_CLASSES, pixels=args.pixels)
    rows = []
    todo = [r for r in test.itertuples() if (str(r.iid),) not in done]
    for k, r in enumerate(tqdm(todo)):
        img = ex.image(r.iid); t = int(r.label)
        row = dict(image_name=r.iid, ground_truth=r.cls, lighting=r.lighting)
        for view, im in make_views(img, ex.box_array(r.iid, r.cls), ex.box_array(r.iid)).items():
            pred, z, p, _ = q.classify(im)
            row[f"pred_{view}"] = qc.EXDARK_CLASSES[pred]
            row[f"correct_{view}"] = bool(pred == t)
            row[f"margin_{view}"] = float(z[t] - np.delete(z, t).max())
        rows.append(row)
        if len(rows) >= 100 or k == len(todo) - 1:
            qc.append_csv(rows, raw); rows = []
    print("->", raw)


if __name__ == "__main__":
    main()
