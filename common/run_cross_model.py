#!/usr/bin/env python
"""
Cross-model metrics and statistical tests for all four models

Outputs stored in results/common/:
  data_availability.csv        what each model has, per analysis
  rq3_accuracy.csv             accuracy + 95% bootstrap CI per model x variant
  rq3_bg_gap.csv               paired accuracy gaps (BG-Gap = Mixed-Same - Mixed-Rand) + McNemar
  rq3_oal_shift.csv            paired OAL change when only the background changes
  rq1_in9.csv                  OAL correct vs incorrect on ImageNet-9 variants
  rq1_exdark.csv               OAL correct vs incorrect on ExDark (pred and target maps)
  exdark_accuracy.csv          ExDark accuracy per model, overall and by lighting
  rq2_*.csv                    degradation sweep (only models that have run it)
  context_cross_model.csv      ExDark context ablation per model
  deletion_cross_model.csv     faithfulness of each model's heatmap method
  fig_*.png, SUMMARY.md
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import stats as S  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = REPO / "results" / "common"
MODELS = ["CLIP RN50", "CLIP ViT-B/16", "LLaVA-1.5-7B", "Qwen3-VL-8B"]
COLORS = {"CLIP RN50": "#6b8fb3", "CLIP ViT-B/16": "#2f5d8a", "LLaVA-1.5-7B": "#d0612f", "Qwen3-VL-8B": "#3b7d8c"}
VARS = ["original", "mixed_same", "mixed_rand"]
AVAIL = []                                   # (model, analysis, status, detail)


def _b(col):
    """True/False (bool or text) -> 0/1."""
    return col.astype(str).str.strip().str.lower().isin(["true", "1", "1.0"]).astype(int)


def note(model, analysis, status, detail=""):
    AVAIL.append(dict(model=model, analysis=analysis, status=status, detail=detail))


def rd(p):
    p = REPO / p
    return pd.read_csv(p) if p.exists() else None


# =============================================================== adapters: ImageNet-9
def in9_per_image():
    """model -> long DataFrame(cond, key, label, cls, correct[, oal, mask_area]) for classification."""
    out = {}
    # ---- CLIP RN50: row order = sorted files (checked against the Qwen pilot's file list)
    preds = {v: rd(f"clip_rn50/results/classification/predictions_{v}.csv") for v in VARS}
    if all(p is not None for p in preds.values()):
        ok = all((preds[v].true_index.values == preds["original"].true_index.values).all() for v in VARS)
        ids = None
        q = rd("results/qwen3vl/pilot_256px/classification/qwen3vl_original.csv")
        if q is not None and len(q) == len(preds["original"]) and (q.true_idx.values == preds["original"].true_index.values).all():
            ids = q.rel_path.str.extract(r"(n\d+_\d+)")[0].values
        rows = []
        for v, p in preds.items():
            rows.append(pd.DataFrame(dict(cond=v, key=ids if ids is not None else np.arange(len(p)),
                                          label=p.true_index, cls=p.true_class.str.lower(),
                                          correct=(p.true_index == p.predicted_index).astype(int))))
        d = pd.concat(rows)
        # check the alignment against RN50's own OAL file, which has foreground ids
        o = rd("clip_rn50/results/oal_full/oal_predictions.csv")
        o = o if o is not None else rd("clip_rn50/results/oal/oal_predictions.csv")
        if o is not None and ids is None:                    # take ids from RN50's own full OAL file
            oo = o[o.variant == "original"].reset_index(drop=True)
            if len(oo) == len(preds["original"]) and (oo.true_index.values == preds["original"].true_index.values).all():
                ids = oo.foreground_id.values
                d["key"] = d["key"].astype(object)
                for v in VARS:
                    d.loc[d.cond == v, "key"] = ids
        if o is not None and ids is not None:
            m = d.merge(o.rename(columns={"foreground_id": "key", "variant": "cond"})[["cond", "key", "predicted_index"]],
                        on=["cond", "key"])
            agree = (m.label.eq(m.label) & (m.correct == (m.predicted_index == m.label).astype(int))).mean()
            note("CLIP RN50", "in9 row->id alignment check", "ok" if agree > 0.95 else "CHECK",
                 f"{agree:.0%} of {len(m)} OAL-file images agree with the row-order pairing")
        out["CLIP RN50"] = d
        note("CLIP RN50", "in9 classification", "per-image" if ok else "CHECK", "pairing by row order (files sorted)")
    # ---- LLaVA
    l = rd("llava/results/llava_in9_full.csv")
    if l is not None:
        out["LLaVA-1.5-7B"] = l.rename(columns={"iid": "key"})[["cond", "key", "label", "cls", "correct", "oal", "mask_area"]]
        note("LLaVA-1.5-7B", "in9 classification + OAL", "per-image", "grad-norm at projector output, all 3 x 4,050")
    # ---- Qwen: full run if present, else the 256-px pilot classification
    q = rd("results/qwen3vl/in9/qwen_in9_full.csv")
    if q is not None:
        m = chosen_qwen_method()
        q = q.rename(columns={"iid": "key"}); q["oal"] = q[f"oal_{m}"]
        out["Qwen3-VL-8B"] = q[["cond", "key", "label", "cls", "correct", "oal", "mask_area"]]
        note("Qwen3-VL-8B", "in9 classification + OAL", "per-image", f"448 px, method {m}")
    else:
        rows = []
        for v in VARS:
            p = rd(f"results/qwen3vl/pilot_256px/classification/qwen3vl_{v}.csv")
            if p is not None:
                rows.append(pd.DataFrame(dict(cond=v, key=p.rel_path.str.extract(r"(n\d+_\d+)")[0], label=p.true_idx,
                                              cls=p.true_class, correct=p.correct)))
        if rows:
            out["Qwen3-VL-8B"] = pd.concat(rows)
            note("Qwen3-VL-8B", "in9 classification", "per-image (pilot)", "256 px pilot; full 448-px run pending on Sol")
    note("CLIP ViT-B/16", "in9 classification", "summary only",
         "results/clip_vitb16/imagenet9 has accuracy.csv + summaries; per-image predictions not in repo")
    return out


def in9_oal_tables():
    """model -> long DataFrame(cond, key, correct, oal, mask_area, cls) for RQ1/RQ3 OAL."""
    out = {}
    full = rd("clip_rn50/results/oal_full/oal_predictions.csv")
    o = full if full is not None else rd("clip_rn50/results/oal/oal_predictions.csv")
    if o is not None:
        out["CLIP RN50"] = pd.DataFrame(dict(cond=o.variant, key=o.foreground_id, correct=_b(o.correct),
                                             oal=o.oal, mask_area=o.object_area_fraction, cls=o.true_class.str.lower()))
        note("CLIP RN50", "in9 OAL", "per-image" if full is not None else "per-image (pilot)",
             f"Grad-CAM, {o.foreground_id.nunique()} images per variant")
    cls_tabs = in9_per_image()
    for m in ("LLaVA-1.5-7B", "Qwen3-VL-8B"):
        if m in cls_tabs and "oal" in cls_tabs[m]:
            out[m] = cls_tabs[m]
    if "Qwen3-VL-8B" not in out:
        a = rd("results/qwen3vl/pilot_256px/attribution/attr.csv")
        if a is not None:
            out["Qwen3-VL-8B"] = pd.DataFrame(dict(cond=a.condition, key=a.id, correct=a.correct, oal=a.oal,
                                                   mask_area=a.mask_area, cls=a.true_idx))
            out["Qwen3-VL-8B"] = out["Qwen3-VL-8B"][out["Qwen3-VL-8B"].cond.isin(VARS)]
            note("Qwen3-VL-8B", "in9 OAL", "per-image (pilot)",
                 "256 px, gi_main (misses DeepStack paths), 300 ids, half chosen as hard: RQ1 sample is not random")
    return out


def chosen_qwen_method():
    for d in ("exdark_deletion", "in9_deletion"):
        f = REPO / "results/qwen3vl" / d / "chosen_method.txt"
        if f.exists():
            return f.read_text().split()[0]
    return "gi_all"


# =============================================================== RQ3
def rq3(cls_tabs):
    acc, gaps = [], []
    for m in MODELS:
        if m in cls_tabs:
            d = cls_tabs[m]
            for v in VARS:
                acc.append(dict(model=m, variant=v, source="recomputed", **S.acc_ci(d[d.cond == v].correct)))
            w = d.pivot_table(index="key", columns="cond", values="correct", aggfunc="first")
            for a, b, name in (("mixed_same", "mixed_rand", "BG-Gap (same - rand)"),
                               ("original", "mixed_same", "original - same"),
                               ("original", "mixed_rand", "original - rand")):
                gaps.append(dict(model=m, comparison=name, source="recomputed", **S.paired_acc_diff(w[a], w[b])))
    v = rd("results/clip_vitb16/imagenet9/accuracy.csv")
    if v is not None:
        for r in v.itertuples():
            acc.append(dict(model="CLIP ViT-B/16", variant=r.variant, source="summary", n=r.n, accuracy=r.accuracy,
                            ci_lo=r.ci_lo, ci_hi=r.ci_hi))
        a = v.set_index("variant").accuracy
        for x, y, name in (("mixed_same", "mixed_rand", "BG-Gap (same - rand)"),
                           ("original", "mixed_same", "original - same"), ("original", "mixed_rand", "original - rand")):
            gaps.append(dict(model="CLIP ViT-B/16", comparison=name, source="summary (no paired CI)",
                             n_pairs=int(v.n.iloc[0]), diff_pts=(a[x] - a[y]) * 100))
    acc, gaps = pd.DataFrame(acc), pd.DataFrame(gaps)
    acc.to_csv(OUT / "rq3_accuracy.csv", index=False); gaps.to_csv(OUT / "rq3_bg_gap.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ms = [m for m in MODELS if m in set(acc.model)]
    wbar = 0.8 / len(ms)
    for i, m in enumerate(ms):
        s = acc[acc.model == m].set_index("variant").reindex(VARS)
        x = np.arange(3) + (i - (len(ms) - 1) / 2) * wbar
        ax[0].bar(x, s.accuracy * 100, wbar, color=COLORS[m], label=m,
                  yerr=[(s.accuracy - s.ci_lo) * 100, (s.ci_hi - s.accuracy) * 100], capsize=2)
    ax[0].set_xticks(range(3), ["Original", "Mixed-Same", "Mixed-Rand"]); ax[0].set_ylim(70, 100)
    ax[0].set(ylabel="accuracy (%)", title="RQ3: accuracy on ImageNet-9 (95% CI)"); ax[0].legend(frameon=False, fontsize=8)
    g = gaps[gaps.comparison == "BG-Gap (same - rand)"].set_index("model").reindex(ms)
    err = [(g.diff_pts - g.diff_ci_lo).fillna(0), (g.diff_ci_hi - g.diff_pts).fillna(0)] if "diff_ci_lo" in g else None
    ax[1].bar(range(len(ms)), g.diff_pts, color=[COLORS[m] for m in ms])
    for i, (m, r) in enumerate(g.iterrows()):
        has = pd.notna(r.get("diff_ci_lo", np.nan))
        if has:
            ax[1].errorbar(i, r.diff_pts, yerr=[[r.diff_pts - r.diff_ci_lo], [r.diff_ci_hi - r.diff_pts]], color="k", capsize=3)
        top = r.diff_ci_hi if has else r.diff_pts
        ax[1].text(i, top + 0.3, f"{r.diff_pts:.1f}" + ("" if has else "*"), ha="center", fontsize=9)
    ax[1].set_xticks(range(len(ms)), ms, fontsize=8)
    ax[1].set(ylabel="Mixed-Same minus Mixed-Rand (pts)", title="BG-Gap, paired bootstrap 95% CI (* = no per-image data)")
    for a_ in ax: a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT / "fig_rq3_accuracy_bg_gap.png", dpi=200); plt.close(fig)
    return acc, gaps


def rq1_in9_and_shift(oal_tabs):
    rows, shifts = [], []
    for m in MODELS:
        if m not in oal_tabs:
            continue
        d = oal_tabs[m]
        for v in VARS:
            s = d[d.cond == v]
            rows.append(dict(model=m, variant=v, source="recomputed",
                             **S.compare(s[s.correct == 1].oal, s[s.correct == 0].oal)))
        w = d.pivot_table(index="key", columns="cond", values="oal", aggfunc="first")
        for a, b in (("original", "mixed_same"), ("mixed_same", "mixed_rand"), ("original", "mixed_rand")):
            if a in w and b in w:
                shifts.append(dict(model=m, comparison=f"{a} -> {b}", **S.paired_shift(w[a], w[b])))
    v = rd("results/clip_vitb16/imagenet9/oal_summary_gradcam_L11.csv")
    if v is not None:
        for r in v.itertuples():
            rows.append(dict(model="CLIP ViT-B/16", variant=r.variant, source="summary", n_correct=r.n_correct,
                             n_incorrect=r.n_incorrect, median_correct=r.median_oal_correct,
                             median_incorrect=r.median_oal_incorrect, p_value=r.p_value, cliffs_delta=r.cliffs_delta))
        note("CLIP ViT-B/16", "in9 OAL", "summary only", "Grad-CAM L11 summary; RQ3 paired OAL shift needs per-image file")
    t = pd.DataFrame(rows)
    t["p_holm"] = S.holm(t.p_value)
    t.to_csv(OUT / "rq1_in9.csv", index=False)
    sh = pd.DataFrame(shifts)
    if len(sh):
        sh["p_holm"] = S.holm(sh.wilcoxon_p)
    sh.to_csv(OUT / "rq3_oal_shift.csv", index=False)
    return t, sh


# =============================================================== ExDark RQ1
def exdark():
    rows, acc = [], []
    l = rd("llava/results/exdark_test_per_image.csv")
    tabs = {}
    if l is not None:
        tabs["LLaVA-1.5-7B"] = l.assign(oal_pred=l.oal_pred, oal_target=l.oal_target)
        note("LLaVA-1.5-7B", "exdark RQ1", "per-image", f"{len(l)} test images")
    q = rd("results/qwen3vl/exdark/exdark_test_per_image.csv")
    if q is not None:
        m = chosen_qwen_method()
        tabs["Qwen3-VL-8B"] = q.assign(oal_pred=q[f"oal_pred_{m}"], oal_target=q[f"oal_target_{m}"])
        note("Qwen3-VL-8B", "exdark RQ1", "per-image", f"method {m}")
    else:
        note("Qwen3-VL-8B", "exdark RQ1", "pending", "qwen/run_exdark.py on Sol")
    r = rd("clip_rn50/results/exdark/attribution/full/oal_table.csv")
    if r is not None:
        usable = ~(_b(r.no_target_box).astype(bool) | _b(r.target_cropped_out).astype(bool))
        tabs["CLIP RN50"] = pd.DataFrame(dict(iid=r.image_name, cls=r.ground_truth, lighting=r.lighting,
                                              correct=_b(r.correct), oal_pred=r.oal_gradcam_RN50_pred,
                                              oal_target=r.oal_gradcam_RN50_target,
                                              mask_area=r.orig_target_area_fraction, usable=usable))
        note("CLIP RN50", "exdark RQ1", "per-image", f"{len(r)} test images ({int(usable.sum())} usable for OAL)")
    else:
        note("CLIP RN50", "exdark RQ1", "missing", "not run yet (proposal: RQ1 on ExDark for every model)")
    for m in [m for m in MODELS if m in tabs]:
        d = tabs[m]
        u = d[d.usable] if "usable" in d else d                 # RN50/ViT: drop images whose target box is cropped out
        for mf in ("pred", "target"):
            rows.append(dict(model=m, map_for=mf, source="recomputed",
                             **S.compare(u[u.correct == 1][f"oal_{mf}"], u[u.correct == 0][f"oal_{mf}"])))
        acc.append(dict(model=m, lighting="all", source="recomputed", **S.acc_ci(d.correct)))
        for lt, g in d.groupby("lighting"):
            acc.append(dict(model=m, lighting=lt, source="recomputed", **S.acc_ci(g.correct)))
    v = rd("results/clip_vitb16/exdark_rq1/rq1_tests.csv")
    if v is not None:
        for r in v[v.subset == "usable"].to_dict("records"):
            rows.append(dict(model="CLIP ViT-B/16", source="summary", **{k: r[k] for k in r if k != "subset"}))
        note("CLIP ViT-B/16", "exdark RQ1", "summary only", "rq1_tests.csv; per-image OAL not in repo")
    vc = rd("results/clip_vitb16/exdark_context/context_ablation.csv")
    if vc is not None:
        acc.append(dict(model="CLIP ViT-B/16", lighting="all", source="recomputed from context_ablation.csv",
                        **S.acc_ci(vc.correct_full.astype(float))))
        for lt, g in vc.groupby("lighting"):
            acc.append(dict(model="CLIP ViT-B/16", lighting=lt, source="recomputed from context_ablation.csv",
                            **S.acc_ci(g.correct_full.astype(float))))
    t = pd.DataFrame(rows); t["p_holm"] = S.holm(t.p_value)
    t.to_csv(OUT / "rq1_exdark.csv", index=False)
    pd.DataFrame(acc).to_csv(OUT / "exdark_accuracy.csv", index=False)
    # consistency check: our recomputation of LLaVA should match Kacy's own rq1_tests.csv
    k = rd("llava/exdark_rq1/rq1_tests.csv")
    if k is not None and "LLaVA-1.5-7B" in tabs:
        mine = t[(t.model == "LLaVA-1.5-7B")].set_index("map_for")
        theirs = k[k.subset == "usable"].set_index("map_for")
        diff = (mine.loc[theirs.index, "median_diff"] - theirs.median_diff).abs().max()
        note("LLaVA-1.5-7B", "exdark RQ1 recomputation check", "ok" if diff < 1e-6 else "CHECK",
             f"max |median_diff| difference vs Kacy's rq1_tests.csv = {diff:.2g}")
    for m, path in (("CLIP RN50", "clip_rn50/results/exdark/attribution/full/rq1_tests.csv"),):
        k = rd(path)
        if k is not None and m in tabs:
            mine = t[t.model == m].set_index("map_for"); theirs = k[k.subset == "usable"].set_index("map_for")
            diff = (mine.loc[theirs.index, "median_diff"] - theirs.median_diff).abs().max()
            note(m, "exdark RQ1 recomputation check", "ok" if diff < 1e-6 else "CHECK",
                 f"max |median_diff| difference vs teammate's rq1_tests.csv = {diff:.2g}")
    return t


# =============================================================== RQ2
def rq2():
    srcs = {"LLaVA-1.5-7B": ["llava/results/imagenet9_rq2/rq2_llava.csv", "llava/imagenet9_rq2/rq2_llava.csv"],
            "Qwen3-VL-8B": ["results/qwen3vl/rq2/rq2_qwen.csv"]}
    order = ["clean", "dark_1", "dark_2", "dark_3", "blur_1", "blur_2", "blur_3"]
    acc, oal, trend, drop = [], [], [], []
    for m, paths in srcs.items():
        d = next((rd(p) for p in paths if rd(p) is not None), None)
        if d is None:
            note(m, "rq2 degradation sweep", "pending", "script written, not run yet")
            continue
        if m == "Qwen3-VL-8B":
            d["oal"] = d[f"oal_{chosen_qwen_method()}"]
        note(m, "rq2 degradation sweep", "per-image", f"{d.iid.nunique()} images")
        conds = [c for c in order if c in set(d.cond)]
        A = d.pivot_table(index="iid", columns="cond", values="correct", aggfunc="first")[conds]
        O = d.pivot_table(index="iid", columns="cond", values="oal", aggfunc="first")[conds]
        for c in conds:
            r = dict(model=m, cond=c, **S.acc_ci(A[c]))
            if c != "clean":
                r.update(S.paired_acc_diff(A[c], A["clean"]))
                oal.append(dict(model=m, cond=c, **S.paired_shift(O["clean"], O[c])))
            acc.append(r)
        for kind in ("dark", "blur"):
            cs = ["clean"] + [c for c in conds if c.startswith(kind)]
            trend.append(dict(model=m, series=kind, outcome="OAL", **S.severity_trend(O[cs])))
            trend.append(dict(model=m, series=kind, outcome="correct", **S.severity_trend(A[cs].astype(float))))
        tab, _ = S.drop_predicts_error(d[["iid", "cond", "correct", "oal", "mask_area", "cls"]])
        drop += [dict(model=m, **r) for r in tab.to_dict("records")]
    note("CLIP RN50", "rq2 degradation sweep", "missing", "use common/degrade.py on rq2_image_list.csv")
    note("CLIP ViT-B/16", "rq2 degradation sweep", "missing", "use common/degrade.py on rq2_image_list.csv")
    for name, rows in (("rq2_accuracy", acc), ("rq2_oal", oal), ("rq2_trend", trend), ("rq2_drop_predicts_error", drop)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


# =============================================================== context + deletion
def context():
    rows = []
    note("CLIP RN50", "exdark context ablation", "missing", "optional extra (not in the proposal)")
    srcs = {"CLIP ViT-B/16": "results/clip_vitb16/exdark_context/context_ablation.csv",
            "LLaVA-1.5-7B": "llava/exdark_context/context_raw.csv",
            "Qwen3-VL-8B": "results/qwen3vl/exdark_context/context_raw.csv"}
    for m, p in srcs.items():
        d = rd(p)
        if d is None:
            note(m, "exdark context ablation", "missing"); continue
        note(m, "exdark context ablation", "per-image", f"{len(d)} images")
        for c in [c for c in d.columns if c.startswith("correct_")]:
            d[c] = d[c].astype(str).str.lower().isin(["true", "1"]).astype(float)
        for v in ["full", "obj_only", "obj_crop", "no_target", "no_objects"]:
            if f"correct_{v}" in d:
                rows.append(dict(model=m, view=v, **S.acc_ci(d[f"correct_{v}"])))
        pf = S.paired_acc_diff(d.correct_full, d.correct_obj_only)
        rows.append(dict(model=m, view="full - obj_only (pts)", accuracy=pf["diff_pts"] / 100,
                         ci_lo=pf["diff_ci_lo"] / 100, ci_hi=pf["diff_ci_hi"] / 100, n=pf["n_pairs"],
                         mcnemar_p=pf["mcnemar_p"], context_needed=pf["n_only_a_correct"], context_misled=pf["n_only_b_correct"]))
    pd.DataFrame(rows).to_csv(OUT / "context_cross_model.csv", index=False)
    return pd.DataFrame(rows)


def deletion():
    rows = []
    for m, p in (("CLIP RN50", "clip_rn50/results/exdark/attribution/full/deletion/deletion_summary.csv"),
                 ("CLIP ViT-B/16", "results/clip_vitb16/exdark_deletion/blur_summary.csv"),
                 ("LLaVA-1.5-7B", "llava/exdark_deletion/blur_summary.csv"),
                 ("Qwen3-VL-8B", "results/qwen3vl/exdark_deletion/blur_summary.csv")):
        d = rd(p)
        if d is None:
            note(m, "exdark deletion test", "missing"); continue
        note(m, "exdark deletion test", "summary", p)
        rows += [dict(model=m, **r) for r in d.to_dict("records")]
    pd.DataFrame(rows).to_csv(OUT / "deletion_cross_model.csv", index=False)


# =============================================================== figure + summary
def fig_rq1(t_in9, t_ex):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    for a_, t, keyc, title in ((ax[0], t_in9, "variant", "ImageNet-9 (map for predicted class)"),
                               (ax[1], t_ex[t_ex.map_for == "target"] if len(t_ex) else t_ex, "map_for",
                                "ExDark (map for target class)")):
        if not len(t):
            continue
        t = t.dropna(subset=["cliffs_delta"]).reset_index(drop=True)
        labels = [f"{r.model} · {getattr(r, keyc).replace('_', '-')}" if keyc == "variant" else r.model for r in t.itertuples()]
        for i, r in enumerate(t.itertuples()):
            lo, hi = getattr(r, "cliffs_ci_lo", np.nan), getattr(r, "cliffs_ci_hi", np.nan)
            a_.errorbar(r.cliffs_delta, i, xerr=[[r.cliffs_delta - lo], [hi - r.cliffs_delta]] if pd.notna(lo) else None,
                        fmt="o", color=COLORS[r.model], capsize=3, mfc="white" if r.source != "recomputed" else COLORS[r.model])
        a_.axvline(0, color="grey", lw=0.8, ls="--"); a_.set_yticks(range(len(t)), labels, fontsize=7); a_.invert_yaxis()
        a_.set(xlabel="Cliff's delta (> 0: correct answers have higher OAL)", title=title)
        a_.spines[["top", "right"]].set_visible(False)
    fig.suptitle("RQ1: do correct answers put more attribution on the object? (open marker = summary, no CI)")
    fig.tight_layout(); fig.savefig(OUT / "fig_rq1_effect_sizes.png", dpi=200); plt.close(fig)


def md(df, cols, fmt=3):
    d = df[[c for c in cols if c in df]].copy()
    for c in d.select_dtypes("number").columns:
        v = d[c].dropna()
        if len(v) and (v == v.round()).all() and (c.startswith("n") or c.endswith("_n")):
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{int(x)}")
        else:
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else (f"{x:.2e}" if 0 < abs(x) < 1e-3 else f"{x:.{fmt}f}"))
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in d.to_numpy())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cls_tabs = in9_per_image()
    acc, gaps = rq3(cls_tabs)
    t_in9, sh = rq1_in9_and_shift(in9_oal_tables())
    t_ex = exdark()
    rq2(); ctx = context(); deletion()
    fig_rq1(t_in9, t_ex)
    av = pd.DataFrame(AVAIL).drop_duplicates(["model", "analysis"], keep="last")
    av.to_csv(OUT / "data_availability.csv", index=False)

    a = acc.pivot_table(index="model", columns="variant", values="accuracy", aggfunc="first").reindex(columns=VARS) * 100
    g = gaps[gaps.comparison == "BG-Gap (same - rand)"].set_index("model")
    a["BG-Gap (pts)"] = g.diff_pts
    a["BG-Gap 95% CI"] = [f"[{r.diff_ci_lo:.1f}, {r.diff_ci_hi:.1f}]" if pd.notna(r.get("diff_ci_lo", np.nan)) else "n/a (summary)"
                          for _, r in g.reindex(a.index).iterrows()]
    a["McNemar p"] = g.get("mcnemar_p")
    a = a.reindex([m for m in MODELS if m in a.index]).reset_index()
    txt = ["# Cross-model results (generated by common/run_cross_model.py)",
           "", "Same tests for every model (common/stats.py). `source=summary` rows are copied from a teammate's "
           "summary file because no per-image file is in the repo yet; they have no recomputed CI.",
           "", "## RQ3: accuracy on ImageNet-9 (%) and background gap", "", md(a, list(a.columns), 2),
           "", "## RQ1: OAL of correct vs incorrect answers, ImageNet-9", "",
           md(t_in9, ["model", "variant", "source", "n_correct", "n_incorrect", "median_correct", "median_incorrect",
                      "cliffs_delta", "cliffs_ci_lo", "cliffs_ci_hi", "p_value", "p_holm"]),
           "", "## RQ3: paired OAL change when only the background changes", "",
           md(sh, ["model", "comparison", "n_pairs", "median_delta", "delta_ci_lo", "delta_ci_hi", "wilcoxon_p", "p_holm"]) if len(sh) else "(none)",
           "", "## RQ1: ExDark", "",
           md(t_ex, ["model", "map_for", "source", "n_correct", "n_incorrect", "median_correct", "median_incorrect",
                     "median_diff", "cliffs_delta", "cliffs_ci_lo", "cliffs_ci_hi", "p_value", "p_holm"]),
           "", "## ExDark context ablation (accuracy)", "",
           md(ctx, ["model", "view", "n", "accuracy", "ci_lo", "ci_hi", "mcnemar_p"]) if len(ctx) else "(none)",
           "", "## Data availability", "", md(av, ["model", "analysis", "status", "detail"])]
    (OUT / "SUMMARY.md").write_text("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()