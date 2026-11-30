#!/usr/bin/env python
"""
RQ1 on natural low light: Qwen3-VL-8B on the ExDark test split (2,531 images, 12 classes),
same images, boxes and prompt as LLaVA. One forward pass, and maps for BOTH the predicted
letter and the target letter (as in the ViT-B/16 and LLaVA analyses).

  python run_exdark.py                                   # downloads the HF zip once
  python run_exdark.py --exdark_zip /scratch/$USER/ExDark.zip --limit 40   # smoke test

Outputs (out_dir): exdark_test_per_image.csv (one row per image, LLaVA's columns + per-method OAL)
                   exdark_boxes.csv (boxes of the test images, so analysis needs no zip)
                   maps/
"""
import argparse, time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import qwen_common as qc

REPO = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test_list", default=str(REPO / "llava/results/exdark_test_per_image.csv"))
    ap.add_argument("--exdark_zip", default=None)
    ap.add_argument("--out_dir", default="../results/qwen3vl/exdark")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pixels", type=int, default=qc.TARGET_PIXELS)
    ap.add_argument("--no_maps", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    ex = qc.ExDark(args.test_list, args.exdark_zip)
    test = ex.test.head(args.limit) if args.limit else ex.test
    bx = []
    for iid in test.iid:
        g = ex.boxes[iid]
        bx += [dict(iid=iid, cls=c, x1=a, y1=b, x2=c2, y2=d) for c, a, b, c2, d in
               zip(g["class"], g.x1, g.y1, g.x2, g.y2)]
    pd.DataFrame(bx).to_csv(out / "exdark_boxes.csv", index=False)

    csv = out / "exdark_test_per_image.csv"
    done = qc.done_keys(csv, ["iid"])
    q = qc.Qwen(qc.EXDARK_CLASSES, pixels=args.pixels)
    mw = None if args.no_maps else qc.MapWriter(out / "maps")
    todo = [r for r in test.itertuples() if (str(r.iid),) not in done]
    print(f"{len(test)} test images, {len(todo)} to do")
    rows, t0 = [], time.time()
    for k, r in enumerate(tqdm(todo)):
        img = ex.image(r.iid)
        label = int(r.label)
        mask = qc.box_mask(img.size, ex.box_array(r.iid, r.cls))
        res = q.attribute(img, explain=("pred", label))
        row = dict(iid=r.iid, cls=r.cls, lighting=r.lighting, label=label, W=img.size[0], H=img.size[1],
                   n_target_boxes=len(ex.box_array(r.iid, r.cls)),
                   n_classes=ex.boxes[r.iid]["class"].nunique(),
                   **qc.result_row(res, label, mask, qc.EXDARK_CLASSES))
        # LLaVA/ViT naming: oal_pred_* (predicted-letter map) and oal_target_* (target-letter map)
        row = {(k2.replace("oal_true_", "oal_target_") if k2.startswith("oal_true_")
                else k2.replace("oal_", "oal_pred_", 1) if k2.startswith("oal_") else k2): v
               for k2, v in row.items()}
        rows.append(row)
        if mw:
            mw.add("exdark", r.iid, "pred", res["maps"]["pred"])
            if res["pred"] != label:
                mw.add("exdark", r.iid, "true", res["maps"][label])
        if len(rows) >= 50 or k == len(todo) - 1:
            qc.append_csv(rows, csv); rows = []
            if mw: mw.flush()
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {csv}")


if __name__ == "__main__":
    main()
