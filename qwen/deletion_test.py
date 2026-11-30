#!/usr/bin/env python
"""
Faithfulness check for the Qwen heatmap methods (decides which method we report),
same design as Sahana's deletion_test.py and Kacy's c4_del_run.py:

For each image, rank the 32x32-px token cells by each method's map (ViT-block maps are
average-pooled 2x2 onto the same grid), replace the top 5/10/20/40% of cells with a
blurred copy (and, separately, with the image mean), and measure the drop in the
predicted letter's logit. Compare against 3 random orderings. A faithful method
removes more evidence than random.

  python deletion_test.py --dataset exdark [--exdark_zip ...] --sample 300
  python deletion_test.py --dataset in9 --data_root /scratch/$USER/bg_challenge --sample 300

Output: <out_dir>/deletion_long_raw.csv  (image_name, correct, replace, method, seed, fraction, logit_drop, prob_drop)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter
from tqdm import tqdm

import qwen_common as qc

REPO = Path(__file__).resolve().parents[1]
FRACS = [0.05, 0.10, 0.20, 0.40]


def softmax(z):
    e = np.exp(z - z.max()); return e / e.sum()


def to_cells(a, gh, gw):
    a = np.asarray(a, np.float32)
    if a.shape == (gh, gw):
        return a
    return a.reshape(gh, a.shape[0] // gh, gw, a.shape[1] // gw).mean((1, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["exdark", "in9"], default="exdark")
    ap.add_argument("--data_root", help="bg_challenge root (in9)")
    ap.add_argument("--test_list", default=str(REPO / "llava/results/exdark_test_per_image.csv"))
    ap.add_argument("--exdark_zip", default=None)
    ap.add_argument("--prev_csv", default=None, help="earlier Qwen run, to stratify the sample by correctness")
    ap.add_argument("--sample", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--replace", nargs="+", default=["blur", "mean"])
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--pixels", type=int, default=qc.TARGET_PIXELS)
    args = ap.parse_args()
    out = Path(args.out_dir or f"../results/qwen3vl/{args.dataset}_deletion"); out.mkdir(parents=True, exist_ok=True)
    raw = out / "deletion_long_raw.csv"

    if args.dataset == "exdark":
        ex = qc.ExDark(args.test_list, args.exdark_zip)
        pool = ex.test.rename(columns={"iid": "key"})
        load = lambda key: ex.image(key)
        classes = qc.EXDARK_CLASSES
        prev = args.prev_csv or "../results/qwen3vl/exdark/exdark_test_per_image.csv"
    else:
        items = qc.in9_items(args.data_root, "original")
        pool = pd.DataFrame([dict(key=str(p), label=l, iid=i) for l, _, i, p in items])
        load = lambda key: Image.open(key).convert("RGB")
        classes = qc.IN9_CLASSES
        prev = args.prev_csv or "../results/qwen3vl/in9/qwen_in9_full.csv"

    rng0 = np.random.default_rng(0)
    if Path(prev).exists():                       # stratify by earlier correctness
        p = pd.read_csv(prev)
        if "cond" in p:
            p = p[p.cond == "original"]
        idcol = "iid"
        cmap = dict(zip(p[idcol].astype(str), p.correct))
        pool["prev_correct"] = (pool.iid if "iid" in pool else pool.key).astype(str).map(cmap)
        frac = min(1.0, args.sample / len(pool)); sel = []
        for c in (1, 0):
            ids = np.where(pool.prev_correct == c)[0]
            if len(ids):
                sel += list(rng0.choice(ids, max(1, round(frac * len(ids))), replace=False))
        sel = np.sort(sel)
    else:
        sel = np.sort(rng0.choice(len(pool), min(args.sample, len(pool)), replace=False))
    pool = pool.iloc[sel]
    done = qc.done_keys(raw, ["image_name"])
    q = qc.Qwen(classes, pixels=args.pixels)
    rows = []
    todo = [r for r in pool.itertuples() if (Path(str(r.key)).name,) not in done]
    print(f"{len(pool)} images sampled, {len(todo)} to do, methods {q.methods}")
    for k, r in enumerate(tqdm(todo)):
        name = Path(str(r.key)).name
        im = qc.resize_for_model(load(r.key), args.pixels)
        W, H = im.size; gh, gw = H // qc.FACTOR, W // qc.FACTOR; NC = gh * gw
        res = q.attribute(im, resize=False)
        pred, base = res["pred"], res["logits"]
        arr = np.asarray(im, np.float32)
        repl = {"blur": np.asarray(im.filter(ImageFilter.GaussianBlur(radius=0.036 * max(W, H))), np.float32),
                "mean": np.broadcast_to(arr.mean((0, 1), keepdims=True), arr.shape)}
        rng = np.random.default_rng(1000 + k)
        orders = {m: np.argsort(-(to_cells(a, gh, gw).ravel() + 1e-9 * rng.random(NC)))
                  for m, a in res["maps"]["pred"].items()}
        for s in range(args.seeds):
            orders[f"random_s{s}"] = rng.permutation(NC)
        for rp in args.replace:
            for meth, order in orders.items():
                for f in FRACS:
                    cm = np.zeros(NC, np.float32); cm[order[:max(1, round(f * NC))]] = 1
                    pm = np.kron(cm.reshape(gh, gw), np.ones((qc.FACTOR, qc.FACTOR), np.float32))[..., None]
                    x = Image.fromarray((arr * (1 - pm) + repl[rp] * pm).round().astype(np.uint8))
                    _, z, _, _ = q.classify(x, resize=False)
                    rows.append(dict(image_name=name, correct=int(pred == int(r.label)), replace=rp,
                                     method="random" if meth.startswith("random") else meth, seed=meth,
                                     fraction=f, logit_drop=float(base[pred] - z[pred]),
                                     prob_drop=float(softmax(base)[pred] - softmax(z)[pred])))
        if (k + 1) % 10 == 0 or k == len(todo) - 1:
            qc.append_csv(rows, raw); rows = []
    print("->", raw)


if __name__ == "__main__":
    main()
