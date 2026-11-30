"""
Shared code for the Qwen3-VL-8B branch (CSE598 Group 11, Aditi).

Everything that has to stay identical across the Qwen scripts lives here:
model loading, input resolution, the multiple-choice prompt (same wording as
LLaVA), letter scoring, data loading for ImageNet-9 and ExDark, the
attribution methods, and OAL.

Attribution: why it differs from the pilot
-------------------------------------------
The pilot (pilot/qwen3vl_attribution.py) took gradient x input at the
language model's `inputs_embeds`. Qwen3-VL also injects visual features from
intermediate vision layers straight into the first LLM layers ("DeepStack").
Those paths bypass `inputs_embeds`, so the pilot ignored part of the evidence.
The pilot also ran at the default 256 x 256 input, which gives only an 8 x 8
token grid for ImageNet-9.

Here a single forward pass records the main merger output, every DeepStack
merger output, and chosen vision-block outputs, and one backward pass per
explained letter gives all of these maps at once:

  gi_main        ReLU(sum_d grad*act) at the main merger output (= pilot method)
  gi_all         same, summed over the main AND all DeepStack mergers
                 (first-order contribution of every visual path)
  gradcam_main   Grad-CAM at the main merger output (channel weights = mean grad)
  gradnorm_main  ||grad|| per token at the main merger output
                 (the method Kacy uses for LLaVA, for cross-model comparison)
  gradcam_vitL{k} Grad-CAM on vision block k, at patch resolution (2x finer)

Which one to report is decided by the deletion test (deletion_test.py), the
same rule Sahana uses: largest gain over random deletion, not nicest overlays.

Token geometry (verified against the HF image processor, see tests/):
  vision-block tokens are ordered (t, h/2, w/2, 2, 2), i.e. each 2x2 merge
  window is contiguous; merged tokens are row-major on the (h/2, w/2) grid.
"""
import os
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
PATCH, MERGE = 16, 2
FACTOR = PATCH * MERGE                 # 32 px per merged token
TARGET_PIXELS = 448 * 448              # ImageNet-9 224 px -> 448 x 448 -> 14 x 14 tokens

IN9_CLASSES = ["dog", "bird", "wheeled vehicle", "reptile", "carnivore",
               "insect", "musical instrument", "primate", "fish"]
EXDARK_CLASSES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat",
                  "Chair", "Cup", "Dog", "Motorbike", "People", "Table"]
LETTERS = "ABCDEFGHIJKL"
BG_VARIANTS = ["original", "mixed_same", "mixed_rand"]
ID_RE = re.compile(r"(n\d+_\d+)")
IMG_EXTS = {".jpeg", ".jpg", ".png"}
MAIN_METHODS = ["gi_main", "gi_all", "gradcam_main", "gradnorm_main"]


# ============================================================ prompt
def build_prompt(classes):
    """Identical wording to Kacy's LLaVA prompt (llava_attr.build_prompt)."""
    letters = LETTERS[:len(classes)]
    opts = "\n".join(f"{l}. {c}" for l, c in zip(letters, classes))
    return (f"What is the main object in this image?\n{opts}\n"
            "Answer with the option's letter only.")


# ============================================================ model
def target_size(w, h, pixels=TARGET_PIXELS):
    """(W', H'): same aspect ratio, area ~= pixels, both multiples of 32."""
    s = (pixels / (w * h)) ** 0.5
    W = max(FACTOR, int(round(w * s / FACTOR)) * FACTOR)
    H = max(FACTOR, int(round(h * s / FACTOR)) * FACTOR)
    return W, H


def resize_for_model(img, pixels=TARGET_PIXELS):
    W, H = target_size(*img.size, pixels)
    return img.convert("RGB").resize((W, H), Image.BICUBIC)


class Qwen:
    """Model + processor + letter ids + hooks. One object per process."""

    def __init__(self, classes, model_id=MODEL_ID, pixels=TARGET_PIXELS,
                 vit_layers="auto", device_map="auto"):
        if os.environ.get("QWEN_TINY_TEST"):          # CPU unit test with random weights
            from tests.tiny_model import load_tiny
            self.model, self.processor = load_tiny()
        else:
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_id, dtype=torch.bfloat16, device_map=device_map).eval()
            self.processor = AutoProcessor.from_pretrained(model_id)
        self.model.requires_grad_(False)
        # We resize images ourselves to multiples of 32, so the processor must not resize again.
        ip = self.processor.image_processor
        ip.size = {"shortest_edge": FACTOR * FACTOR, "longest_edge": 8192 * 8192}
        for k in ("min_pixels", "max_pixels"):
            if hasattr(ip, k):
                setattr(ip, k, FACTOR * FACTOR if k == "min_pixels" else 8192 * 8192)

        self.classes, self.pixels = list(classes), pixels
        self.letters = LETTERS[:len(classes)]
        self.prompt = build_prompt(self.classes)
        ids = []
        for L in self.letters:
            t = self.processor.tokenizer.encode(L, add_special_tokens=False)
            assert len(t) == 1, f"letter {L} is not one token: {t}"
            ids.append(t[0])
        self.letter_ids = torch.tensor(ids)

        vis = self.model.model.visual
        self.vis = vis
        self.deepstack_idx = list(vis.deepstack_visual_indexes)
        depth = len(vis.blocks)
        if vit_layers == "auto":
            # first DeepStack layer: everything visual downstream depends on it;
            # last block: input of the main merger only.
            vit_layers = sorted({self.deepstack_idx[0], depth - 1})
        self.vit_layers = list(vit_layers)
        self.methods = MAIN_METHODS + [f"gradcam_vitL{k}" for k in self.vit_layers]
        self._store, self._hooks, self._record = {}, [], False
        self._hook(vis.merger, "main")
        for i, m in enumerate(vis.deepstack_merger_list):
            self._hook(m, f"ds{i}")
        for k in self.vit_layers:
            self._hook(vis.blocks[k], f"vit{k}")

    def _hook(self, module, name):
        def fn(_, __, out):
            if self._record:
                self._store[name] = out[0] if isinstance(out, tuple) else out
        self._hooks.append(module.register_forward_hook(fn))

    @property
    def device(self):
        return self.model.device

    # -------------------------------------------------------- inputs
    def inputs(self, img):
        """img: PIL already at model size (resize_for_model)."""
        conv = [{"role": "user", "content": [{"type": "image", "image": img},
                                             {"type": "text", "text": self.prompt}]}]
        x = self.processor.apply_chat_template(conv, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to(self.device)
        t, h, w = x["image_grid_thw"][0].tolist()
        W, H = img.size
        if (h * PATCH, w * PATCH) != (H, W):
            raise RuntimeError(f"processor resized {W}x{H} to {w * PATCH}x{h * PATCH}; "
                               "check image_processor.size in this transformers version")
        return x

    def _letters(self, logits_last):
        z = logits_last.float()
        lid = self.letter_ids.to(z.device)
        ll = z[lid]
        full = z.detach().softmax(-1)
        return ll, dict(letter_mass=float(full[lid].sum()),
                        on_letters=int(int(z.detach().argmax()) in lid.tolist()))

    # -------------------------------------------------------- forward only
    @torch.inference_mode()
    def classify(self, img, resize=True):
        """img: PIL (any size; resize=False if already at model size). Returns pred, letter logits, probs, extras."""
        x = self.inputs(resize_for_model(img, self.pixels) if resize else img.convert("RGB"))
        z = self.model(**x, logits_to_keep=1).logits[0, -1]
        ll, ex = self._letters(z)
        ll = ll.cpu().numpy()
        p = np.exp(ll - ll.max()); p /= p.sum()
        return int(ll.argmax()), ll, p, ex

    # -------------------------------------------------------- forward + backward
    def attribute(self, img, explain=("pred",), resize=True):
        """
        img: PIL (any size).  explain: iterable of letter indices or "pred".
        Returns dict with pred, logits, probs, letter_mass, on_letters, size (W', H'),
        and maps[which][method] -> np.float32 2-D map on the token (or patch) grid,
        where which is "pred" or the class index.
        """
        im = resize_for_model(img, self.pixels) if resize else img.convert("RGB")
        x = self.inputs(im)
        x["pixel_values"] = x["pixel_values"].detach().float().requires_grad_(True)
        t, h, w = x["image_grid_thw"][0].tolist()
        gh, gw = h // MERGE, w // MERGE
        self._store = {}
        self._record = True
        try:
            with torch.enable_grad():
                z = self.model(**x, logits_to_keep=1).logits[0, -1]
                ll, ex = self._letters(z)
                pred = int(ll.argmax())
                names = ["main"] + [f"ds{i}" for i in range(len(self.deepstack_idx))] + \
                        [f"vit{k}" for k in self.vit_layers]
                acts = [self._store[n] for n in names]
                todo = []
                for e in explain:
                    c = pred if e == "pred" else int(e)
                    if c not in todo:
                        todo.append(c)
                grads = {}
                for j, c in enumerate(todo):
                    grads[c] = torch.autograd.grad(ll[c], acts, retain_graph=j < len(todo) - 1)
        finally:
            self._record = False
            self._store = {}

        A = {n: a.detach().float() for n, a in zip(names, acts)}
        out_maps = {}
        for c, gs in grads.items():
            G = {n: g.float() for n, g in zip(names, gs)}
            m = {}
            a, g = A["main"], G["main"]
            gi = (a * g).sum(-1)
            m["gi_main"] = gi.clamp(min=0)
            tot = gi.clone()
            for i in range(len(self.deepstack_idx)):
                tot = tot + (A[f"ds{i}"] * G[f"ds{i}"]).sum(-1)
            m["gi_all"] = tot.clamp(min=0)
            m["gradcam_main"] = (a * g.mean(0, keepdim=True)).sum(-1).clamp(min=0)
            m["gradnorm_main"] = g.norm(dim=-1)
            for k, v in m.items():
                m[k] = v.view(t, gh, gw).mean(0)
            for k in self.vit_layers:
                a, g = A[f"vit{k}"], G[f"vit{k}"]
                cam = (a * g.mean(0, keepdim=True)).sum(-1).clamp(min=0)
                cam = cam.view(t, gh, gw, MERGE, MERGE).permute(0, 1, 3, 2, 4).reshape(t, h, w).mean(0)
                m[f"gradcam_vitL{k}"] = cam
            out_maps[c] = {k: v.cpu().numpy().astype(np.float32) for k, v in m.items()}

        lln = ll.detach().cpu().numpy()
        p = np.exp(lln - lln.max()); p /= p.sum()
        res = dict(pred=pred, logits=lln, probs=p, size=im.size, **ex)
        res["maps"] = {("pred" if e == "pred" else int(e)): out_maps[pred if e == "pred" else int(e)]
                       for e in explain}
        return res


# ============================================================ OAL
def to_frame(mask, size):
    """bool / 0-255 / soft mask (H,W) -> soft mask in [0,1] at (W', H') = size, area-averaged."""
    m = np.asarray(mask)
    if m.dtype == bool:
        m = m.astype(np.float32)
    elif m.max() > 1:
        m = m.astype(np.float32) / 255.0
    W, H = size
    if m.shape != (H, W):
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((W, H), Image.BOX),
                       np.float32) / 255.0
    return m.astype(np.float32)


def upsample(amap, size):
    W, H = size
    t = torch.from_numpy(np.asarray(amap, np.float32))[None, None]
    return F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)[0, 0].clamp(min=0).numpy()


def oal(amap, soft_mask):
    """Returns (oal, attribution share inside, mask area). NaN when undefined."""
    H, W = soft_mask.shape
    a = upsample(amap, (W, H))
    area, total = float(soft_mask.mean()), float(a.sum())
    if area <= 0 or total <= 0:
        return float("nan"), float("nan"), area
    inside = float((a * soft_mask).sum()) / total
    return inside / area, inside, area


# ============================================================ ImageNet-9
def in9_base(root, variant):
    b = Path(root) / variant
    return b / "val" if (b / "val").is_dir() else b


def in9_items(root, variant, limit_per_class=None):
    """[(label, cls_dir, iid, path)] sorted; iid = foreground id (same across variants)."""
    base = in9_base(root, variant)
    if not base.is_dir():
        raise FileNotFoundError(base)
    out = []
    for cdir in sorted(p for p in base.iterdir() if p.is_dir()):
        label = int(cdir.name.split("_", 1)[0])
        files = sorted(f for f in cdir.iterdir() if f.suffix.lower() in IMG_EXTS)
        if limit_per_class:
            files = files[:limit_per_class]
        for f in files:
            m = ID_RE.search(f.stem)
            out.append((label, cdir.name, m.group(1) if m else f.stem, f))
    return out


def in9_mask(root, cls_dir, iid):
    base = in9_base(root, "fg_mask")
    for cand in (base / cls_dir / f"{iid}.npy", base / cls_dir / f"{iid}.png",
                 base / cls_dir / f"{iid}.JPEG"):
        if cand.exists():
            break
    else:
        hits = list((base / cls_dir).glob(f"*{iid}*"))
        if not hits:
            raise FileNotFoundError(f"no fg_mask for {cls_dir}/{iid} under {base}")
        cand = hits[0]
    if cand.suffix == ".npy":
        m = np.load(cand)
    else:
        m = np.array(Image.open(cand).convert("L")) > 127
    m = np.asarray(m)
    if m.ndim == 3:
        m = m.any(axis=-1) if m.shape[-1] <= 4 else m.any(axis=0)
    return m.astype(bool)


# ============================================================ ExDark
class ExDark:
    """
    Same images and boxes as LLaVA: the HF zip SatwikKambham/ex-dark (metadata.csv: x, y, w, h)
    and the shared 2,531-image test list (llava/results/exdark_test_per_image.csv: iid, cls,
    lighting, label). Pass --exdark_zip to use a copy already on Sol.
    """

    def __init__(self, test_list, zip_path=None):
        import io, zipfile
        import pandas as pd
        self.io = io
        if zip_path is None:
            from huggingface_hub import hf_hub_download
            zip_path = hf_hub_download("SatwikKambham/ex-dark", "ExDark.zip", repo_type="dataset")
        self.zf = zipfile.ZipFile(zip_path)
        names = self.zf.namelist()
        self.zn = {os.path.basename(n): n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))}
        meta = next(n for n in names if os.path.basename(n) == "metadata.csv")
        ann = pd.read_csv(io.BytesIO(self.zf.read(meta)))
        low = {c.lower(): c for c in ann.columns}
        a = ann.rename(columns={low["file_name"]: "file_name", low["class"]: "class"}).copy()
        a["x1"], a["y1"] = a[low["x"]].astype(float), a[low["y"]].astype(float)
        a["x2"], a["y2"] = a.x1 + a[low["w"]].astype(float), a.y1 + a[low["h"]].astype(float)
        cmap = {c.lower(): c for c in EXDARK_CLASSES}
        a["class"] = a["class"].astype(str).str.strip().map(lambda s: cmap.get(s.lower(), s))
        self.boxes = {f: g for f, g in a.groupby("file_name")}
        t = pd.read_csv(test_list)
        self.test = t[["iid", "cls", "lighting", "label"]].drop_duplicates("iid").reset_index(drop=True)
        missing = [f for f in self.test.iid if f not in self.zn or f not in self.boxes]
        if missing:
            raise RuntimeError(f"{len(missing)} test images missing from zip/metadata, e.g. {missing[:3]}")

    def image(self, iid):
        return Image.open(self.io.BytesIO(self.zf.read(self.zn[iid]))).convert("RGB")

    def box_array(self, iid, cls=None):
        g = self.boxes[iid]
        if cls is not None:
            g = g[g["class"] == cls]
        return g[["x1", "y1", "x2", "y2"]].to_numpy()


def box_mask(size, boxes):
    """size (W,H) in original pixels; boxes (x1,y1,x2,y2) -> bool mask (H,W)."""
    W, H = size
    m = np.zeros((H, W), bool)
    for x1, y1, x2, y2 in boxes:
        m[max(0, int(y1)):max(0, int(np.ceil(y2))), max(0, int(x1)):max(0, int(np.ceil(x2)))] = True
    return m


# ============================================================ maps on disk
class MapWriter:
    """Appends float16 maps to shard files <dir>/maps_<k>.npz; key = 'cond|iid|which|method'."""

    def __init__(self, d):
        self.d = Path(d); self.d.mkdir(parents=True, exist_ok=True)
        self.buf = {}
        self.k = len(list(self.d.glob("maps_*.npz")))

    def add(self, cond, iid, which, maps):
        for meth, a in maps.items():
            self.buf[f"{cond}|{iid}|{which}|{meth}"] = a.astype(np.float16)

    def flush(self):
        if self.buf:
            np.savez_compressed(self.d / f"maps_{self.k:05d}.npz", **self.buf)
            self.k += 1; self.buf = {}


def load_maps(d):
    out = {}
    for f in sorted(Path(d).glob("maps_*.npz")):
        with np.load(f) as z:
            out.update({k: z[k].astype(np.float32) for k in z.files})
    return out


def append_csv(rows, path):
    import pandas as pd
    if rows:
        path = Path(path)
        pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


def done_keys(path, cols):
    import pandas as pd
    if not Path(path).exists():
        return set()
    d = pd.read_csv(path, usecols=cols)
    return set(map(tuple, d[cols].astype(str).to_numpy()))


# ============================================================ one CSV row per pass
def result_row(res, label, mask, classes):
    """
    res: Qwen.attribute(..., explain=("pred", label)) output; mask: object mask at ORIGINAL resolution.
    oal_<m>      map for the predicted letter (what RQ1 compares, as in LLaVA/ViT)
    oal_true_<m> map for the true letter (same as oal_<m> when the answer is correct)
    """
    sm = to_frame(mask, res["size"])
    p, z = res["probs"], res["logits"]
    row = dict(pred=res["pred"], pred_class=classes[res["pred"]], correct=int(res["pred"] == label),
               on_letters=res["on_letters"], letter_mass=round(res["letter_mass"], 5),
               p_pred=float(p[res["pred"]]), p_true=float(p[label]),
               margin=float(z[label] - np.delete(z, label).max()),
               mask_area=float(sm.mean()), grid=f"{res['size'][1] // FACTOR}x{res['size'][0] // FACTOR}")
    for which, pref in (("pred", "oal_"), (label, "oal_true_")):
        for meth, a in res["maps"][which].items():
            row[pref + meth] = oal(a, sm)[0]
    row.update({f"p_{LETTERS[i]}": round(float(v), 5) for i, v in enumerate(p)})
    return row
