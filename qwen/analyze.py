#!/usr/bin/env python
"""
CPU analysis for every Qwen3-VL-8B run. Output file names and columns match the
ViT-B/16 and LLaVA analyses, so the slides and common/run_cross_model.py can treat
all models the same way. All tests come from common/stats.py.

  python analyze.py deletion            # FIRST: choose the heatmap method (writes chosen_method.txt)
  python analyze.py in9                 # RQ1 + RQ3 on ImageNet-9
  python analyze.py rq2                 # RQ2 darkening / blur sweep
  python analyze.py exdark              # RQ1 on ExDark (+ size control, logistic, per class, error types)
  python analyze.py context             # ExDark context ablation
  python analyze.py all                 # everything whose inputs exist

  --method gi_all   overrides the deletion-test choice
"""
import argparse, sys, warnings
warnings.filterwarnings("ignore")
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import stats as S  # noqa: E402
import qwen_common as qc  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEAL, ORANGE, GREY = "#3b7d8c", "#d0612f", "#8a8a8a"
ORDER_RQ2 = ["clean", "dark_1", "dark_2", "dark_3", "blur_1", "blur_2", "blur_3"]


def show(df, cols):
    """Print the columns that exist (small or degenerate runs may lack some)."""
    print(df[[c for c in cols if c in df.columns]].round(3).to_string(index=False))


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def chosen_method(res, override):
    if override:
        return override
    for d in ("exdark_deletion", "in9_deletion"):
        f = Path(res) / d / "chosen_method.txt"
        if f.exists():
            return f.read_text().split()[0]
    print("  (no deletion-test choice yet: using gi_all; run `analyze.py deletion` first)")
    return "gi_all"


# ===================================================================== deletion
def run_deletion(res, _):
    for d in ("exdark_deletion", "in9_deletion"):
        f = Path(res) / d / "deletion_long_raw.csv"
        if not f.exists():
            continue
        raw = pd.read_csv(f); out = f.parent
        print(f"\n== deletion test ({d}): {raw.image_name.nunique()} images")
        best = None
        for rp, g in raw.groupby("replace"):
            tab = S.deletion_summary(g)
            tab.to_csv(out / f"{rp}_summary.csv", index=False)
            print(f"  replace={rp}\n" + tab.round(3).to_string(index=False))
            if rp == "blur":
                best = tab.iloc[0]
            long = g.groupby(["image_name", "correct", "method", "fraction"], as_index=False)[["logit_drop", "prob_drop"]].mean()
            long.to_csv(out / f"deletion_long_{rp}.csv", index=False)
        if best is None:
            best = tab.iloc[0]
        ok = best.mean_gain_over_random > 0 and best.frac_images_beating_random_at_10pct > 0.5
        (out / "chosen_method.txt").write_text(
            f"{best.method}\nmean gain over random = {best.mean_gain_over_random:.3f} logits; "
            f"beats random on {best.frac_images_beating_random_at_10pct:.0%} of images at 10% deletion\n"
            + ("" if ok else "WARNING: no method clearly beats random deletion; treat OAL results as weak.\n"))
        print(f"  chosen method: {best.method}" + ("" if ok else "  (WARNING: does not clearly beat random)"))
        # figure: gain vs fraction
        g = raw[raw["replace"] == "blur"] if "blur" in set(raw["replace"]) else raw
        d_ = g.groupby(["image_name", "method", "fraction"], as_index=False).logit_drop.mean()
        rnd = d_[d_.method == "random"].set_index(["image_name", "fraction"]).logit_drop
        fig, ax = plt.subplots(figsize=(6, 3.6))
        for m, gg in d_[d_.method != "random"].groupby("method"):
            gain = (gg.set_index(["image_name", "fraction"]).logit_drop - rnd).groupby(level="fraction").mean()
            ax.plot(gain.index * 100, gain.values, marker="o", label=m, lw=2.2 if m == best.method else 1.2)
        ax.axhline(0, color=GREY, lw=0.8, ls="--")
        ax.set(xlabel="% of cells deleted (blur)", ylabel="logit drop minus random",
               title="Qwen3-VL-8B deletion test: which map finds the evidence?")
        ax.legend(frameon=False, fontsize=7); _style(ax)
        fig.savefig(out / "fig_gain_vs_fraction.png", dpi=200, bbox_inches="tight"); plt.close(fig)


# ===================================================================== ImageNet-9
def run_in9(res, method):
    f = Path(res) / "in9" / "qwen_in9_full.csv"
    if not f.exists():
        print(f"skip in9: {f} missing"); return
    d = pd.read_csv(f); out = f.parent
    col = f"oal_{method}"
    conds = [c for c in qc.BG_VARIANTS if c in set(d.cond)]
    print(f"\n== ImageNet-9: {d.iid.nunique()} objects, {len(d)} passes, method {method}")
    print(f"  answers off the letters (top token not A-I): {(d.on_letters == 0).mean():.2%}")

    # ---- RQ3 accuracy + background gap
    acc = pd.DataFrame([dict(variant=c, **S.acc_ci(d[d.cond == c].correct)) for c in conds])
    acc.to_csv(out / "accuracy.csv", index=False); print(acc.round(4).to_string(index=False))
    w = d.pivot(index="iid", columns="cond", values="correct")
    gaps = []
    for a, b, name in (("mixed_same", "mixed_rand", "BG-Gap (same - rand)"),
                       ("original", "mixed_same", "original - same"), ("original", "mixed_rand", "original - rand")):
        if a in w and b in w:
            gaps.append(dict(comparison=name, **S.paired_acc_diff(w[a], w[b])))
    gaps = pd.DataFrame(gaps); gaps.to_csv(out / "bg_gap.csv", index=False)
    print(gaps.round(4).to_string(index=False))
    pc = d.groupby(["cond", "cls"]).correct.mean().unstack(0)[conds]
    pc.to_csv(out / "per_class_accuracy.csv")

    # ---- heatmap sanity: which methods put more than uniform attribution on the object?
    ms = [c[4:] for c in d.columns if c.startswith("oal_") and not c.startswith("oal_true_")]
    sel = pd.DataFrame([dict(method=m, **S.object_selectivity(d[(d.cond == "original") & (d.correct == 1)][f"oal_{m}"]))
                        for m in ms])
    sel.to_csv(out / "method_selectivity.csv", index=False)
    print("\n  object selectivity on correct Original answers (OAL > 1 = better than uniform):\n" +
          sel.round(3).to_string(index=False))

    # ---- RQ1 within ImageNet-9 (correct vs incorrect, per variant)
    rows = []
    for c in conds:
        s = d[d.cond == c].copy()
        r = S.compare(s[s.correct == 1][col], s[s.correct == 0][col])
        s["size_bin"] = s.groupby("cls").mask_area.transform(lambda x: pd.qcut(x, 3, labels=False, duplicates="drop"))
        rows.append(dict(variant=c, method=method, **r, **S.stratified_auc(s, ["cls", "size_bin"], val=col)))
    rq1 = pd.DataFrame(rows); rq1.to_csv(out / f"oal_summary_{method}.csv", index=False)
    print("\n  RQ1 (OAL of correct vs incorrect):")
    show(rq1, ["variant", "n_correct", "n_incorrect", "median_correct", "median_incorrect", "cliffs_delta",
               "p_value", "strat_auc"])

    # ---- RQ3 on attribution: does OAL move when only the background changes? (paired)
    wo = d.pivot(index="iid", columns="cond", values=col)
    sh = pd.DataFrame([dict(comparison=f"{a} -> {b}", method=method, **S.paired_shift(wo[a], wo[b]))
                       for a, b in (("original", "mixed_same"), ("mixed_same", "mixed_rand"), ("original", "mixed_rand"))
                       if a in wo and b in wo])
    sh.to_csv(out / f"rq3_oal_shift_{method}.csv", index=False)
    print("\n  RQ3 paired OAL change:\n" + sh.round(3).to_string(index=False))

    # ---- figures
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(acc))
    ax[0].bar(x, acc.accuracy * 100, color=TEAL, yerr=[(acc.accuracy - acc.ci_lo) * 100, (acc.ci_hi - acc.accuracy) * 100], capsize=3)
    ax[0].set_xticks(x, [c.replace("_", "-") for c in acc.variant]); ax[0].set_ylim(max(0, acc.accuracy.min() * 100 - 15), 100)
    ax[0].set(ylabel="accuracy (%)", title="Accuracy (95% bootstrap CI)")
    for i, a in enumerate(acc.accuracy):
        ax[0].text(i, a * 100 + 0.6, f"{a * 100:.1f}", ha="center", fontsize=8)
    wbar = 0.38
    b1 = ax[1].bar(x - wbar / 2, rq1.median_correct, wbar, color=TEAL, label="correct")
    b2 = ax[1].bar(x + wbar / 2, rq1.median_incorrect, wbar, color=ORANGE, label="incorrect")
    ax[1].bar_label(b1, fmt="%.2f", fontsize=7); ax[1].bar_label(b2, fmt="%.2f", fontsize=7)
    ax[1].axhline(1, ls="--", lw=0.8, color=GREY); ax[1].set_xticks(x, [c.replace("_", "-") for c in rq1.variant])
    ax[1].set(ylabel="median OAL", title=f"OAL by correctness ({method})"); ax[1].legend(frameon=False, fontsize=8)
    for a_ in ax: _style(a_)
    fig.suptitle("Qwen3-VL-8B on ImageNet-9"); fig.tight_layout()
    fig.savefig(out / "fig_in9.png", dpi=200); plt.close(fig)


# ===================================================================== RQ2
def run_rq2(res, method):
    f = Path(res) / "rq2" / "rq2_qwen.csv"
    if not f.exists():
        print(f"skip rq2: {f} missing"); return
    d = pd.read_csv(f); out = f.parent; col = f"oal_{method}"
    conds = [c for c in ORDER_RQ2 if c in set(d.cond)]
    full = d.groupby("iid").cond.nunique(); d = d[d.iid.isin(full[full == len(conds)].index)].copy()
    d["oal"] = d[col]
    print(f"\n== RQ2: {d.iid.nunique()} images x {len(conds)} conditions, method {method}")
    acc = d.pivot(index="iid", columns="cond", values="correct")[conds]
    oal = d.pivot(index="iid", columns="cond", values="oal")[conds]

    rows = []
    for c in conds:
        r = dict(cond=c, **S.acc_ci(acc[c]))
        if c != "clean":
            r.update(S.paired_acc_diff(acc[c], acc["clean"]))
        rows.append(r)
    at = pd.DataFrame(rows); at.to_csv(out / "rq2_accuracy.csv", index=False)
    show(at, ["cond", "accuracy", "ci_lo", "ci_hi", "diff_pts", "diff_ci_lo", "diff_ci_hi", "mcnemar_p"])

    rows = []
    for c in conds[1:]:
        r = dict(cond=c, method=method, **S.paired_shift(oal["clean"], oal[c]))
        st = acc[["clean", c]].min(axis=1) == 1
        rs = S.paired_shift(oal.loc[st, "clean"], oal.loc[st, c])
        r.update({f"stable_{k}": v for k, v in rs.items() if k in ("n_pairs", "median_delta", "delta_ci_lo", "delta_ci_hi", "wilcoxon_p")})
        rows.append(r)
    ot = pd.DataFrame(rows); ot["wilcoxon_p_holm"] = S.holm(ot.wilcoxon_p); ot.to_csv(out / "rq2_oal.csv", index=False)
    show(ot, ["cond", "median_clean", "median_shifted", "median_delta", "delta_ci_lo", "delta_ci_hi", "wilcoxon_p_holm"])

    tr = []
    for kind in ("dark", "blur"):
        cs = ["clean"] + [c for c in conds if c.startswith(kind)]
        if len(cs) > 2:
            tr.append(dict(series=kind, outcome="OAL", **S.severity_trend(oal[cs])))
            tr.append(dict(series=kind, outcome="correct", **S.severity_trend(acc[cs].astype(float))))
    tr = pd.DataFrame(tr); tr.to_csv(out / "rq2_trend.csv", index=False)
    print("\n  Page trend test across severity:\n" + tr.round(4).to_string(index=False))

    tab, txt = S.drop_predicts_error(d[["iid", "cond", "correct", "oal", "mask_area", "cls"]])
    tab.to_csv(out / "rq2_drop_predicts_error.csv", index=False)
    (out / "rq2_drop_predicts_error.txt").write_text(txt); print("\n" + txt)

    rows = []
    for c in conds:
        s = d[d.cond == c].copy()
        r = dict(cond=c, method=method, **S.compare(s[s.correct == 1].oal, s[s.correct == 0].oal))
        if r["n_incorrect"] >= 5:
            s["size_bin"] = s.groupby("cls").mask_area.transform(lambda x: pd.qcut(x, 3, labels=False, duplicates="drop"))
            r.update(S.stratified_auc(s, ["cls", "size_bin"]))
        rows.append(r)
    r1 = pd.DataFrame(rows); r1.to_csv(out / "rq1_degraded.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    a_, o_ = at.set_index("cond"), ot.set_index("cond")
    for kind, colr in (("dark", "tab:purple"), ("blur", "tab:orange")):
        cs = ["clean"] + [c for c in conds if c.startswith(kind)]; x = list(range(len(cs)))
        a = a_.loc[cs]
        ax[0].errorbar(x, a.accuracy * 100, yerr=[(a.accuracy - a.ci_lo) * 100, (a.ci_hi - a.accuracy) * 100],
                       marker="o", capsize=3, color=colr, label=kind)
        o = o_.reindex(cs[1:])
        ax[1].errorbar(x, [0] + list(o.median_delta), yerr=[[0] + list(o.median_delta - o.delta_ci_lo),
                                                            [0] + list(o.delta_ci_hi - o.median_delta)],
                       marker="o", capsize=3, color=colr, label=kind)
        rr = r1.set_index("cond").reindex(cs)
        if "auc" in rr:
            ax[2].plot(x, rr.auc, marker="o", color=colr, label=kind)
    ax[0].set(xlabel="severity (0 = clean)", ylabel="accuracy (%)", title="Accuracy vs severity (95% CI)")
    ax[1].axhline(0, color=GREY, lw=1); ax[1].set(xlabel="severity", ylabel="paired change in OAL vs clean",
                                                  title="Does degradation move attribution off the object?")
    ax[2].axhline(0.5, color=GREY, ls="--", lw=1); ax[2].set(xlabel="severity", ylabel="AUC (correct vs incorrect OAL)",
                                                             title="RQ1 on degraded images")
    for a in ax: a.legend(frameon=False, fontsize=8); _style(a); a.set_xticks([0, 1, 2, 3])
    fig.suptitle(f"Qwen3-VL-8B on ImageNet-9 originals: darkening and blur ({method})"); fig.tight_layout()
    fig.savefig(out / "fig_rq2.png", dpi=200); plt.close(fig)


# ===================================================================== ExDark
def run_exdark(res, method):
    f = Path(res) / "exdark" / "exdark_test_per_image.csv"
    if not f.exists():
        print(f"skip exdark: {f} missing"); return
    d = pd.read_csv(f); out = Path(res) / "exdark_rq1"; out.mkdir(exist_ok=True)
    d["oal_pred"], d["oal_target"] = d[f"oal_pred_{method}"], d[f"oal_target_{method}"]
    print(f"\n== ExDark: {len(d)} images, accuracy {d.correct.mean():.3f}, method {method}")
    acc = S.acc_ci(d.correct); pd.DataFrame([acc]).to_csv(out / "accuracy.csv", index=False)

    rows = []
    for map_for in ("pred", "target"):
        c = f"oal_{map_for}"
        rows.append(dict(map_for=map_for, subset="usable", method=method,
                         **S.compare(d[d.correct == 1][c], d[d.correct == 0][c])))
    rq1 = pd.DataFrame(rows); rq1.to_csv(out / "rq1_tests.csv", index=False)
    show(rq1, ["map_for", "n_correct", "n_incorrect", "median_correct", "median_incorrect", "median_diff",
               "median_diff_ci_lo", "median_diff_ci_hi", "cliffs_delta", "p_value"])

    d["area_quartile"] = pd.qcut(d.mask_area.rank(method="first"), 4, labels=["Q1 smallest", "Q2", "Q3", "Q4 largest"])
    rows = []
    for qn, s in d.groupby("area_quartile", observed=True):
        for map_for in ("pred", "target"):
            c = f"oal_{map_for}"
            rows.append(dict(area_quartile=qn, map_for=map_for, accuracy=s.correct.mean(),
                             area_range=f"{s.mask_area.min():.3f}-{s.mask_area.max():.3f}",
                             **S.compare(s[s.correct == 1][c], s[s.correct == 0][c])))
    pd.DataFrame(rows).to_csv(out / "size_stratified.csv", index=False)

    for map_for in ("target", "pred"):
        _, txt = S.logistic_ladder(d, f"oal_{map_for}", "mask_area", ["C(cls)", "C(lighting)"])
        (out / f"logistic_{map_for}.txt").write_text(txt)
    print("\n  logistic (target map):\n" + (out / "logistic_target.txt").read_text())

    agg = dict(n=("correct", "size"), accuracy=("correct", "mean"), median_oal_pred=("oal_pred", "median"),
               median_oal_target=("oal_target", "median"), median_area=("mask_area", "median"))
    d.groupby("cls").agg(**agg).rename_axis("ground_truth").sort_values("accuracy").to_csv(out / "per_class.csv")
    d.groupby("lighting").agg(**agg).sort_values("accuracy").to_csv(out / "lighting.csv")
    d["n_cls_bin"] = np.select([d.n_classes >= 3, d.n_classes == 2], ["3+ classes", "2 classes"], "1 class")
    d.groupby("n_cls_bin").agg(n=("correct", "size"), accuracy=("correct", "mean")).to_csv(out / "accuracy_by_n_annotated_classes.csv")

    # error types: does a wrong answer name another object that is annotated in the scene?
    bx = pd.read_csv(Path(res) / "exdark" / "exdark_boxes.csv")
    present = bx.groupby("iid")["cls"].apply(set)
    e = d[d.correct == 0].copy()
    e["named_other_annotated"] = [pc in present.get(i, set()) for i, pc in zip(e.iid, e.pred_class)]
    et = e.groupby("cls").agg(named_other_annotated_object=("named_other_annotated", "sum"),
                              n_errors=("named_other_annotated", "size"))
    et["named_unannotated_class"] = et.n_errors - et.named_other_annotated_object
    et["frac_named_other_annotated"] = et.named_other_annotated_object / et.n_errors
    et.rename_axis("ground_truth").to_csv(out / "error_types.csv")
    print(f"  errors naming another annotated object: {e.named_other_annotated.mean():.1%} of {len(e)}")

    predobj(d, bx, res, method, out)

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, map_for in enumerate(("pred", "target")):
        c = np.log10(d[f"oal_{map_for}"] + 0.01)
        grp = [c[d.correct == 1].dropna(), c[d.correct == 0].dropna()]
        if min(len(g) for g in grp) < 2:
            continue
        parts = ax[i].violinplot(grp, showmedians=True)
        for b, colr in zip(parts["bodies"], (TEAL, ORANGE)):
            b.set_facecolor(colr); b.set_alpha(0.6)
        ax[i].axhline(0, color=GREY, ls="--", lw=0.8); ax[i].set_xticks([1, 2], ["correct", "incorrect"])
        r = rq1.set_index("map_for").loc[map_for]
        ttl = f"{map_for} map" + (f": delta={r.cliffs_delta:+.2f}, p={r.p_value:.1e}" if "cliffs_delta" in r and pd.notna(r.cliffs_delta) else "")
        ax[i].set(ylabel="log10 OAL", title=ttl); _style(ax[i])
    fig.suptitle(f"Qwen3-VL-8B on ExDark ({method})"); fig.tight_layout()
    fig.savefig(out / "fig_rq1_violin.png", dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.8))
    for ok, colr, lab in ((1, TEAL, "correct"), (0, ORANGE, "incorrect")):
        s = d[d.correct == ok]; ax.scatter(s.mask_area, s.oal_target, s=6, alpha=0.4, color=colr, label=lab)
    ax.set(xscale="log", yscale="log", xlabel="target box area (fraction of image)", ylabel="OAL (target map)",
           title="OAL is area-dependent"); ax.legend(frameon=False); _style(ax)
    fig.savefig(out / "fig_oal_vs_area.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def predobj(d, bx, res, method, out):
    """Kacy's c6 analysis from saved maps: on errors that name another annotated object,
    does the predicted-letter map sit on that object or on the true target?"""
    md = Path(res) / "exdark" / "maps"
    if not md.exists():
        return
    maps = qc.load_maps(md)
    rows = []
    g = bx.groupby("iid")
    for r in d.itertuples():
        key = f"exdark|{r.iid}|pred|{method}"
        if key not in maps:
            continue
        boxes = g.get_group(r.iid); classes = set(boxes["cls"])
        if r.correct == 0 and r.pred_class in classes and r.pred_class != r.cls:
            grp, named, other = "error", r.pred_class, r.cls
        elif r.correct == 1 and len(classes) >= 2:
            o = boxes[boxes["cls"] != r.cls].copy(); o["a"] = (o.x2 - o.x1) * (o.y2 - o.y1)
            grp, named, other = "control", r.cls, o.groupby("cls").a.sum().idxmax()
        else:
            continue
        size = (int(r.W), int(r.H))
        W2, H2 = qc.target_size(*size)
        row = dict(image_name=r.iid, group=grp, target=r.cls, named=named, other=other, lighting=r.lighting)
        for nm, c in (("named", named), ("other", other)):
            m = qc.to_frame(qc.box_mask(size, boxes[boxes["cls"] == c][["x1", "y1", "x2", "y2"]].to_numpy()), (W2, H2))
            o_, inside, area = qc.oal(maps[key], m)
            row.update({f"oal_{nm}": o_, f"mass_{nm}": inside, f"area_{nm}": area})
        rows.append(row)
    if not rows:
        return
    D = pd.DataFrame(rows); D.to_csv(out / "predobj_per_image.csv", index=False)
    lines = []
    for grp in ("error", "control"):
        s = D[D.group == grp].dropna(subset=["oal_named", "oal_other"])
        if len(s) > 5:
            p = stats.wilcoxon(np.log(s.oal_named + .01), np.log(s.oal_other + .01)).pvalue
            lines.append(f"[{grp}] n={len(s)}  median OAL named {s.oal_named.median():.2f} | other {s.oal_other.median():.2f} "
                         f"| Wilcoxon p={p:.3g} | named higher in {(s.oal_named > s.oal_other).mean():.1%}")
    lines.append("named = the object Qwen answered with; other = the true target (errors) or the largest other object (control).")
    (out / "predobj_vs_target.txt").write_text("\n".join(lines)); print("\n".join(lines))


# ===================================================================== context
def run_context(res, method):
    f = Path(res) / "exdark_context" / "context_raw.csv"
    if not f.exists():
        print(f"skip context: {f} missing"); return
    d = pd.read_csv(f); out = f.parent
    views = ["full", "obj_only", "obj_crop", "no_target", "no_objects"]
    pi = Path(res) / "exdark" / "exdark_test_per_image.csv"
    if pi.exists():
        o = pd.read_csv(pi)[["iid", f"oal_target_{method}"]].rename(columns={"iid": "image_name", f"oal_target_{method}": "oal_target"})
        d = d.merge(o, on="image_name", how="left")
    for v in views:
        d[f"correct_{v}"] = d[f"correct_{v}"].astype(str).str.lower().isin(["true", "1"])
    d["context_effect"] = d.margin_full - d.margin_obj_only
    cf, co, cc = d.correct_full, d.correct_obj_only, d.correct_obj_crop
    d["category"] = np.select([cf & co, cf & ~co, ~cf & co], ["object_sufficient", "context_needed", "context_misled"], "both_fail")
    d["category_crop"] = np.select([cf & cc, cf & ~cc, ~cf & cc], ["object_sufficient", "context_needed", "context_misled"], "both_fail")
    lines = [f"Accuracy by condition (n={len(d)}), 95% bootstrap CI:"]
    for v in views:
        a = S.acc_ci(d[f"correct_{v}"].astype(float))
        lines.append(f"  {v:<11} {a['accuracy'] * 100:5.1f}%  [{a['ci_lo'] * 100:.1f}, {a['ci_hi'] * 100:.1f}]")
    pf = S.paired_acc_diff(d.correct_full.astype(float), d.correct_obj_only.astype(float))
    lines += [f"\nfull - obj_only: {pf['diff_pts']:+.1f} pts [{pf['diff_ci_lo']:+.1f}, {pf['diff_ci_hi']:+.1f}], McNemar p={pf['mcnemar_p']:.2e}",
              "\nCategories (full vs obj_only blur):", d.category.value_counts(normalize=True).round(3).to_string(),
              "\nCategories (full vs obj_crop) - robustness check:", d.category_crop.value_counts(normalize=True).round(3).to_string(),
              f"\nMedian context_effect (margin full - obj_only): {d.context_effect.median():.3f}   (>0 = context helps on average)"]
    by = d.groupby("ground_truth").agg(n=("category", "size"), acc_full=("correct_full", "mean"),
                                       acc_obj_only=("correct_obj_only", "mean"), acc_obj_crop=("correct_obj_crop", "mean"),
                                       acc_no_target=("correct_no_target", "mean"),
                                       context_needed=("category", lambda s: (s == "context_needed").mean()),
                                       context_misled=("category", lambda s: (s == "context_misled").mean()),
                                       median_context_effect=("context_effect", "median")).sort_values("acc_full")
    by.to_csv(out / "context_by_class.csv"); lines.append("\nPer class:\n" + by.round(3).to_string())
    d.groupby("lighting")[["correct_full", "correct_obj_only", "context_effect"]].agg(["mean", "median"]).to_csv(out / "context_by_lighting.csv")
    if "oal_target" in d:
        ok = d[["oal_target", "context_effect"]].dropna()
        rho = stats.spearmanr(ok.oal_target, ok.context_effect)
        lines.append(f"\nSpearman(OAL_target, context_effect) = {rho.correlation:.3f} (p={rho.pvalue:.1e}); NEGATIVE expected if OAL is meaningful")
        d["focus"] = np.where(d.oal_target > 1, "object_focused", "context_focused")
        d["quadrant"] = d.focus + " / " + np.where(cf, "correct", "incorrect")
        qd = d.groupby("quadrant").agg(n=("category", "size"), median_context_effect=("context_effect", "median"),
                                       context_needed=("category", lambda s: (s == "context_needed").mean()),
                                       context_misled=("category", lambda s: (s == "context_misled").mean()))
        qd.to_csv(out / "quadrants.csv"); lines.append("\nAttribution x outcome quadrants:\n" + qd.round(3).to_string())
    d.to_csv(out / "context_ablation.csv", index=False)
    txt = "\n".join(lines); (out / "context_summary.txt").write_text(txt); print("\n== context ablation\n" + txt)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    order = ["object_sufficient", "context_needed", "context_misled", "both_fail"]
    vc = d.category.value_counts(normalize=True).reindex(order).fillna(0)
    ax.bar(order, vc * 100, color=[TEAL, "#7aa36b", ORANGE, GREY]); ax.set_ylabel("% of images")
    ax.set_title("Qwen3-VL-8B ExDark: full image vs object only"); _style(ax)
    fig.savefig(out / "fig_context_categories.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["deletion", "in9", "rq2", "exdark", "context", "all"])
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results/qwen3vl"))
    ap.add_argument("--method", default=None)
    a = ap.parse_args()
    if a.what in ("deletion", "all"):
        run_deletion(a.results, None)
    m = chosen_method(a.results, a.method)
    for w, fn in (("in9", run_in9), ("rq2", run_rq2), ("exdark", run_exdark), ("context", run_context)):
        if a.what in (w, "all"):
            fn(a.results, m)


if __name__ == "__main__":
    main()
