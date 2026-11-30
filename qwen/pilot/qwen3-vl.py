#!/usr/bin/env python
"""
Zero-shot multiple-choice classification on ImageNet-9 (Backgrounds Challenge)
with Qwen3-VL-8B-Instruct.

Prediction = argmax over the logits of the option letters (A-I) at the first
answer position. This never fails to parse, and the per-letter probabilities
are saved so we can use them later (confidence, calibration, etc.).

Expected data layout (after extracting backgrounds_challenge_data.tar.gz):
    <data_root>/<variant>/val/<NN_classname>/*.JPEG
e.g. bg_challenge/original/val/00_dog/n02085620_10074.JPEG
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

CLASSES = ["dog", "bird", "wheeled vehicle", "reptile", "carnivore",
           "insect", "musical instrument", "primate", "fish"]
LETTERS = "ABCDEFGHI"
IMG_EXTS = {".jpeg", ".jpg", ".png"}


def build_prompt():
    # Keep this identical to the prompt Kacy uses for LLaVA so results are comparable.
    options = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, CLASSES))
    return ("What is the main object in this image?\n"
            f"{options}\n"
            "Answer with the option's letter only.")


def find_images(data_root, variant, limit_per_class=None):
    base = Path(data_root) / variant
    if (base / "val").is_dir():
        base = base / "val"
    if not base.is_dir():
        raise FileNotFoundError(f"Not found: {base}")
    items = []
    for cdir in sorted(p for p in base.iterdir() if p.is_dir()):
        label = int(cdir.name.split("_", 1)[0])  # "00_dog" -> 0
        files = sorted(f for f in cdir.iterdir() if f.suffix.lower() in IMG_EXTS)
        if limit_per_class:
            files = files[:limit_per_class]
        items += [(f, label) for f in files]
    return items, base


def load_model(model_id):
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto").eval()
    processor = AutoProcessor.from_pretrained(model_id)
    processor.tokenizer.padding_side = "left"  # needed so position -1 is the answer slot

    letter_ids = []
    for L in LETTERS:
        ids = processor.tokenizer.encode(L, add_special_tokens=False)
        assert len(ids) == 1, f"Letter {L} is not a single token: {ids}"
        letter_ids.append(ids[0])
    return model, processor, torch.tensor(letter_ids)


def make_inputs(processor, images, prompt, device):
    convs = [[{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": prompt}]}] for img in images]
    return processor.apply_chat_template(
        convs, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt", padding=True).to(device)


@torch.inference_mode()
def sanity_check(model, processor, items, prompt, n=5):
    """Free-form generation on a few images to confirm the model really answers with a letter."""
    print("\n--- sanity check (free generation) ---")
    for path, label in items[:n]:
        img = Image.open(path).convert("RGB")
        inputs = make_inputs(processor, [img], prompt, model.device)
        out = model.generate(**inputs, max_new_tokens=10, do_sample=False)
        text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0]
        print(f"{path.name}: true={LETTERS[label]} ({CLASSES[label]})  model said: {text!r}")
    print("--------------------------------------\n")


@torch.inference_mode()
def run_variant(model, processor, letter_ids, variant, args):
    items, base = find_images(args.data_root, variant, args.limit_per_class)
    out_csv = Path(args.out_dir) / f"qwen3vl_{variant}.csv"
    if out_csv.exists() and not args.overwrite:
        print(f"[skip] {out_csv} exists (use --overwrite)")
        return out_csv
    prompt = build_prompt()
    print(f"[{variant}] {len(items)} images from {base}")

    fields = (["variant", "rel_path", "true_idx", "true_class", "pred_idx",
               "pred_class", "correct", "letter_mass"] + [f"p_{L}" for L in LETTERS])
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i in tqdm(range(0, len(items), args.batch_size), desc=variant):
            batch = items[i:i + args.batch_size]
            imgs = [Image.open(p).convert("RGB") for p, _ in batch]
            inputs = make_inputs(processor, imgs, prompt, model.device)
            logits = model(**inputs).logits[:, -1, :].float()       # (B, vocab)
            full_p = logits.softmax(-1)
            lid = letter_ids.to(logits.device)
            letter_mass = full_p[:, lid].sum(-1)                     # how much prob is on A-I at all
            p = logits[:, lid].softmax(-1)                           # renormalised over the 9 options
            preds = p.argmax(-1)
            for (path, label), pr, pv, lm in zip(batch, preds.tolist(), p.tolist(), letter_mass.tolist()):
                row = {"variant": variant,
                       "rel_path": str(path.relative_to(base)),   # e.g. 00_dog/xxx.JPEG -> joins with fg_mask
                       "true_idx": label, "true_class": CLASSES[label],
                       "pred_idx": pr, "pred_class": CLASSES[pr],
                       "correct": int(pr == label), "letter_mass": round(lm, 5)}
                row.update({f"p_{L}": round(v, 5) for L, v in zip(LETTERS, pv)})
                w.writerow(row)
    return out_csv


def summarize(csv_paths):
    summary = {}
    for path in csv_paths:
        with open(path) as fh:
            rows = list(csv.DictReader(fh))
        per_class = defaultdict(list)
        for r in rows:
            per_class[r["true_class"]].append(int(r["correct"]))
        acc = sum(int(r["correct"]) for r in rows) / max(len(rows), 1)
        low_mass = sum(float(r["letter_mass"]) < 0.5 for r in rows)
        summary[rows[0]["variant"] if rows else str(path)] = {
            "n": len(rows), "accuracy": round(acc, 4),
            "n_letter_mass_below_0.5": low_mass,
            "per_class_acc": {c: round(sum(v) / len(v), 4) for c, v in per_class.items()}}
    if "mixed_same" in summary and "mixed_rand" in summary:
        summary["bg_gap_same_minus_rand"] = round(
            summary["mixed_same"]["accuracy"] - summary["mixed_rand"]["accuracy"], 4)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="path to the extracted bg_challenge folder")
    ap.add_argument("--variants", nargs="+", default=["original", "mixed_same", "mixed_rand"])
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--out_dir", default="results_qwen3vl")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--limit_per_class", type=int, default=None, help="e.g. 10 for a quick test")
    ap.add_argument("--sanity", type=int, default=5, help="# images for free-generation check (0 = off)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    model, processor, letter_ids = load_model(args.model)
    print("Prompt:\n" + build_prompt())

    if args.sanity:
        items, _ = find_images(args.data_root, args.variants[0], limit_per_class=1)
        sanity_check(model, processor, items, build_prompt(), n=args.sanity)

    t0 = time.time()
    csvs = [run_variant(model, processor, letter_ids, v, args) for v in args.variants]
    summary = summarize(csvs)
    summary["prompt"] = build_prompt()
    summary["model"] = args.model
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    with open(Path(args.out_dir) / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "prompt"}, indent=2))


if __name__ == "__main__":
    main()