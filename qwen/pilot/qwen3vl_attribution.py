#!/usr/bin/env python
"""
Gradient x embedding attribution + OAL for Qwen3-VL-8B on ImageNet-9.

For each image we run ONE forward + backward pass:
  score  = logit of the predicted letter (A-I) at the answer position
  attr   = ReLU( sum_d  grad(score wrt visual token embedding) * embedding )
           -> one value per visual token -> reshaped to the token grid
  OAL    = (share of attribution on the object mask) / (share of image the mask covers)
           OAL = 1 means "no better than uniform", > 1 means focused on the object.

Conditions:
  original, mixed_same, mixed_rand   (RQ1, RQ3)
  dark, blur  = original image degraded on the fly   (pilot for RQ2)

Which images: we reuse the full-run CSVs to pick object IDs on purpose:
  --n_hard  IDs answered wrong in at least one background condition (gives enough errors for RQ1)
  --n_rand  random other IDs (unbiased control; use these for accuracy on dark/blur)
Every chosen ID is run under ALL conditions, so comparisons are paired.
"""
import argparse, csv, random, re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageFilter
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

CLASSES = ["dog", "bird", "wheeled vehicle", "reptile", "carnivore",
           "insect", "musical instrument", "primate", "fish"]
LETTERS = "ABCDEFGHI"
BG_VARIANTS = ["original", "mixed_same", "mixed_rand"]
ID_RE = re.compile(r"(n\d+_\d+)")


def build_prompt():
    options = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, CLASSES))
    return ("What is the main object in this image?\n"
            f"{options}\n"
            "Answer with the option's letter only.")


# ---------------------------------------------------------------- data
def load_runs(csv_dir):
    """id -> {variant: rel_path, 'label': int, 'correct_<variant>': int}"""
    info = {}
    for v in BG_VARIANTS:
        with open(Path(csv_dir) / f"qwen3vl_{v}.csv") as fh:
            for r in csv.DictReader(fh):
                i = ID_RE.search(r["rel_path"]).group(1)
                d = info.setdefault(i, {"label": int(r["true_idx"])})
                d[v] = r["rel_path"]
                d[f"correct_{v}"] = int(r["correct"])
    return info


def pick_ids(info, n_hard, n_rand, seed):
    rng = random.Random(seed)
    ids = sorted(info)
    hard = [i for i in ids if min(info[i][f"correct_{v}"] for v in BG_VARIANTS) == 0]
    hard = rng.sample(hard, min(n_hard, len(hard)))
    picked = set(hard)
    pool = [i for i in ids if i not in picked]          # truly random, not "easy only"
    rand = rng.sample(pool, min(n_rand, len(pool)))
    return [(i, "hard") for i in hard] + [(i, "random") for i in rand]


def index_masks(data_root):
    mask_root = Path(data_root) / "fg_mask"
    if not mask_root.is_dir():
        raise FileNotFoundError(f"No fg_mask folder at {mask_root}")
    idx = {}
    for p in mask_root.rglob("*"):
        if p.is_file():
            m = ID_RE.search(p.stem)
            if m:
                idx[m.group(1)] = p
    if not idx:
        raise RuntimeError(f"Found no mask files under {mask_root}")
    return idx


def load_mask(path):
    if path.suffix == ".npy":
        m = np.load(path)
    else:
        m = np.array(Image.open(path).convert("L")) > 127
    m = np.asarray(m)
    if m.ndim == 3:
        m = m.any(axis=-1) if m.shape[-1] <= 4 else m.any(axis=0)
    return m.astype(bool)


def load_image(data_root, info_i, cond):
    if cond in BG_VARIANTS:
        return Image.open(Path(data_root) / cond / "val" / info_i[cond]).convert("RGB")
    img = Image.open(Path(data_root) / "original" / "val" / info_i["original"]).convert("RGB")
    if cond == "dark":
        return ImageEnhance.Brightness(img).enhance(0.25)
    if cond == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=4))
    raise ValueError(cond)


# ---------------------------------------------------------------- model
class EmbedCatcher:
    """Replaces the LLM's inputs_embeds with a leaf tensor so we can read its gradient."""
    def __init__(self, lm):
        self.emb = None
        lm.register_forward_pre_hook(self.hook, with_kwargs=True)

    def hook(self, module, args, kwargs):
        e = kwargs.get("inputs_embeds")
        if e is None:
            raise RuntimeError("language_model was not called with inputs_embeds; "
                               "transformers version differs from what this script expects")
        e = e.detach().requires_grad_(True)
        kwargs["inputs_embeds"] = e
        self.emb = e
        return args, kwargs


def setup(model_id):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto").eval()
    model.requires_grad_(False)                      # no weight grads -> low memory
    processor = AutoProcessor.from_pretrained(model_id)
    lm = model.model.language_model
    catcher = EmbedCatcher(lm)
    letter_ids = torch.tensor([processor.tokenizer.encode(L, add_special_tokens=False)[0]
                               for L in LETTERS])
    return model, processor, catcher, letter_ids


def attribute(model, processor, catcher, letter_ids, img, prompt):
    conv = [{"role": "user", "content": [{"type": "image", "image": img},
                                         {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(conv, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors="pt").to(model.device)
    with torch.enable_grad():
        logits = model(**inputs).logits[0, -1].float()
        letter_logits = logits[letter_ids.to(logits.device)]
        probs = letter_logits.softmax(-1)
        pred = int(letter_logits.argmax())
        letter_logits[pred].backward()

    emb, grad = catcher.emb[0].float(), catcher.emb.grad[0].float()
    pos = (inputs["input_ids"][0] == model.config.image_token_id).nonzero().squeeze(-1)
    tok_attr = (grad[pos] * emb[pos]).sum(-1).clamp(min=0)          # (n_visual_tokens,)

    t, h, w = inputs["image_grid_thw"][0].tolist()
    m = model.config.vision_config.spatial_merge_size
    gh, gw = h // m, w // m
    assert tok_attr.numel() == t * gh * gw, (tok_attr.numel(), t, gh, gw)
    amap = tok_attr.view(t, gh, gw).mean(0)
    catcher.emb = None
    return amap.detach().cpu(), pred, probs.detach().cpu()


def oal(amap, mask):
    H, W = mask.shape
    a = F.interpolate(amap[None, None], size=(H, W), mode="bilinear",
                      align_corners=False)[0, 0].clamp(min=0).numpy()
    total, area = a.sum(), mask.mean()
    if total <= 0 or area == 0:
        return float("nan"), float(area)
    return float((a[mask].sum() / total) / area), float(area)


def save_overlay(img, amap, mask, path, title):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    H, W = mask.shape
    a = F.interpolate(amap[None, None], size=(H, W), mode="bilinear")[0, 0].numpy()
    fig, ax = plt.subplots(figsize=(3, 3))
    ax.imshow(img.resize((W, H)))
    ax.imshow(a, cmap="jet", alpha=0.45)
    ax.contour(mask, levels=[0.5], colors="white", linewidths=1.2)
    ax.set_title(title, fontsize=8); ax.axis("off")
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--csv_dir", default="results_qwen3vl", help="full-run CSVs from run_qwen3vl_in9.py")
    ap.add_argument("--out", default="results_qwen3vl_attr/attr.csv")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--conditions", nargs="+", default=BG_VARIANTS + ["dark", "blur"])
    ap.add_argument("--n_hard", type=int, default=150)
    ap.add_argument("--n_rand", type=int, default=150)
    ap.add_argument("--n_examples", type=int, default=6, help="IDs to save heatmap overlays for")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    ex_dir = out.parent / "examples"; ex_dir.mkdir(exist_ok=True)
    info = load_runs(args.csv_dir)
    chosen = pick_ids(info, args.n_hard, args.n_rand, args.seed)
    masks = index_masks(args.data_root)
    chosen = [(i, s) for i, s in chosen if i in masks]
    print(f"{len(chosen)} IDs x {len(args.conditions)} conditions = "
          f"{len(chosen) * len(args.conditions)} passes")

    model, processor, catcher, letter_ids = setup(args.model)
    prompt = build_prompt()
    fields = ["id", "subset", "condition", "true_idx", "pred_idx", "correct",
              "p_true", "oal", "mask_area", "grid"]
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields); w.writeheader()
        for k, (i, subset) in enumerate(tqdm(chosen)):
            mask = load_mask(masks[i]); label = info[i]["label"]
            for cond in args.conditions:
                img = load_image(args.data_root, info[i], cond)
                if mask.shape != (img.height, img.width):
                    mask_c = np.array(Image.fromarray(mask).resize((img.width, img.height))) > 0
                else:
                    mask_c = mask
                amap, pred, probs = attribute(model, processor, catcher, letter_ids, img, prompt)
                o, area = oal(amap, mask_c)
                w.writerow({"id": i, "subset": subset, "condition": cond, "true_idx": label,
                            "pred_idx": pred, "correct": int(pred == label),
                            "p_true": round(float(probs[label]), 5), "oal": round(o, 4),
                            "mask_area": round(area, 4), "grid": f"{amap.shape[0]}x{amap.shape[1]}"})
                if k < args.n_examples:
                    save_overlay(img, amap, mask_c, ex_dir / f"{i}_{cond}.png",
                                 f"{cond}: pred {CLASSES[pred]} "
                                 f"({'correct' if pred == label else 'wrong'}), OAL {o:.2f}")
            fh.flush()
    print(f"wrote {out}  (overlays in {ex_dir})")


if __name__ == "__main__":
    main()