#!/usr/bin/env python
"""
Qwen3-VL-8B on ImageNet-9 (Backgrounds Challenge): classification + attribution + OAL,
for RQ1 (correct vs incorrect) and RQ3 (Original / Mixed-Same / Mixed-Rand).

Every image of every variant gets one forward + backward pass, like LLaVA's
llava_in9_full.csv, so accuracy and OAL come from the same passes.
Resumable: rows already in the CSV are skipped.

  python run_in9.py --data_root /scratch/$USER/bg_challenge                     # full: 3 x 4,050
  python run_in9.py --data_root ... --limit_per_class 5 --out_dir smoke_in9      # smoke test
  python run_in9.py --data_root ... --no_attr                                    # accuracy only (fast)

Outputs (out_dir):  qwen_in9_full.csv   one row per (cond, image)
                    maps/maps_*.npz     float16 heatmaps (not committed: *.npz is git-ignored)
"""
import argparse, time
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

import qwen_common as qc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="extracted bg_challenge folder")
    ap.add_argument("--variants", nargs="+", default=qc.BG_VARIANTS)
    ap.add_argument("--out_dir", default="../results/qwen3vl/in9")
    ap.add_argument("--limit_per_class", type=int, default=None)
    ap.add_argument("--pixels", type=int, default=qc.TARGET_PIXELS)
    ap.add_argument("--no_attr", action="store_true", help="forward only (no OAL)")
    ap.add_argument("--no_maps", action="store_true", help="do not store heatmaps")
    ap.add_argument("--flush_every", type=int, default=50)
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    csv = out / ("qwen_in9_full.csv" if not args.no_attr else "qwen_in9_cls.csv")
    done = qc.done_keys(csv, ["cond", "iid"])
    q = qc.Qwen(qc.IN9_CLASSES, pixels=args.pixels)
    print("prompt:\n" + q.prompt, "\nmethods:", q.methods)
    mw = None if (args.no_attr or args.no_maps) else qc.MapWriter(out / "maps")

    jobs = [(v, it) for v in args.variants for it in qc.in9_items(args.data_root, v, args.limit_per_class)]
    jobs = [(v, it) for v, it in jobs if (v, it[2]) not in done]
    print(f"{len(jobs)} passes to do ({len(done)} already in {csv})")
    rows, t0 = [], time.time()
    for k, (v, (label, cd, iid, path)) in enumerate(tqdm(jobs)):
        img = Image.open(path).convert("RGB")
        base = dict(cond=v, cls=qc.IN9_CLASSES[label], cls_dir=cd, iid=iid, file=path.name, label=label)
        if args.no_attr:
            pred, z, p, ex = q.classify(img)
            base.update(pred=pred, pred_class=qc.IN9_CLASSES[pred], correct=int(pred == label),
                        p_pred=float(p[pred]), p_true=float(p[label]),
                        margin=float(z[label] - np.delete(z, label).max()), **ex)
        else:
            mask = qc.in9_mask(args.data_root, cd, iid)
            res = q.attribute(img, explain=("pred", label))
            base.update(qc.result_row(res, label, mask, qc.IN9_CLASSES))
            if mw:
                mw.add(v, iid, "pred", res["maps"]["pred"])
                if res["pred"] != label:
                    mw.add(v, iid, "true", res["maps"][label])
        rows.append(base)
        if len(rows) >= args.flush_every or k == len(jobs) - 1:
            qc.append_csv(rows, csv); rows = []
            if mw: mw.flush()
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {csv}")


if __name__ == "__main__":
    main()
