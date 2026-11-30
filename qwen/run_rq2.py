#!/usr/bin/env python
"""
RQ2 for Qwen3-VL-8B: ImageNet-9 ORIGINAL images, clean + darkening and blur at three
severities each (common/degrade.py, the same deterministic degradations LLaVA uses).

Images: a fixed class-balanced subset (112 per class = 1,008, seed 0), written to
rq2_image_list.csv. If another model already wrote a list, pass it with --image_list
so all models use identical images.

  python run_rq2.py --data_root /scratch/$USER/bg_challenge
  python run_rq2.py --data_root ... --image_list ../llava/.../rq2_image_list.csv

Output (out_dir): rq2_qwen.csv (one row per (cond, image)), maps/, rq2_image_list.csv
"""
import argparse, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import qwen_common as qc
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from degrade import CONDS, degrade  # noqa: E402


def make_list(root, per_class, seed=0):
    """Same procedure as LLaVA's rq2_run.py: rng(0), per class, sorted choice without replacement."""
    items = qc.in9_items(root, "original")
    rng = np.random.default_rng(seed); rows = []
    for ci in range(len(qc.IN9_CLASSES)):
        its = [it for it in items if it[0] == ci]
        for j in sorted(rng.choice(len(its), min(per_class, len(its)), replace=False)):
            lab, cd, iid, path = its[j]
            rows.append(dict(cls_dir=cd, iid=iid, cls=qc.IN9_CLASSES[ci], label=ci, file=path.name))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", default="../results/qwen3vl/rq2")
    ap.add_argument("--image_list", default=None)
    ap.add_argument("--per_class", type=int, default=112)
    ap.add_argument("--limit_per_class", type=int, default=None, help="smoke test: first N of each class")
    ap.add_argument("--conds", nargs="+", default=CONDS)
    ap.add_argument("--pixels", type=int, default=qc.TARGET_PIXELS)
    ap.add_argument("--no_maps", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    lst = pd.read_csv(args.image_list) if args.image_list else make_list(args.data_root, args.per_class)
    lst.to_csv(out / "rq2_image_list.csv", index=False)
    if args.limit_per_class:
        lst = lst.groupby("label").head(args.limit_per_class)
    base_dir = qc.in9_base(args.data_root, "original")
    csv = out / "rq2_qwen.csv"
    done = qc.done_keys(csv, ["cond", "iid"])
    q = qc.Qwen(qc.IN9_CLASSES, pixels=args.pixels)
    mw = None if args.no_maps else qc.MapWriter(out / "maps")
    todo = [(r, c) for r in lst.itertuples() for c in args.conds if (c, str(r.iid)) not in done]
    print(f"{len(lst)} images x {len(args.conds)} conditions; {len(todo)} passes to do")
    rows, t0 = [], time.time()
    for k, (r, cond) in enumerate(tqdm(todo)):
        path = base_dir / r.cls_dir / r.file if "file" in lst.columns else \
            next((base_dir / r.cls_dir).glob(f"{r.iid}*"))
        img = degrade(Image.open(path).convert("RGB"), cond)
        mask = qc.in9_mask(args.data_root, r.cls_dir, r.iid)
        res = q.attribute(img, explain=("pred", int(r.label)))
        rows.append(dict(cond=cond, cls=r.cls, cls_dir=r.cls_dir, iid=r.iid, label=int(r.label),
                         **qc.result_row(res, int(r.label), mask, qc.IN9_CLASSES)))
        if mw:
            mw.add(cond, r.iid, "pred", res["maps"]["pred"])
        if len(rows) >= 50 or k == len(todo) - 1:
            qc.append_csv(rows, csv); rows = []
            if mw: mw.flush()
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {csv}")


if __name__ == "__main__":
    main()
