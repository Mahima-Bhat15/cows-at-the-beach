#!/usr/bin/env python
"""Stats for qwen3vl_attribution.py output. CPU only.  Usage: python analyze_attribution.py results_qwen3vl_attr/attr.csv"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

path = Path(sys.argv[1] if len(sys.argv) > 1 else "results_qwen3vl_attr/attr.csv")
d = pd.read_csv(path).dropna(subset=["oal"])
conds = [c for c in ["original", "mixed_same", "mixed_rand", "dark", "blur"] if c in d.condition.unique()]
wide = d.pivot(index="id", columns="condition", values="oal")

print(f"{d.id.nunique()} objects, {len(d)} passes, token grid {d.grid.iloc[0]}\n")

# ---- sanity: is the method object-selective at all?
oc = d[(d.condition == "original") & (d.correct == 1)].oal
print("SANITY  OAL on correct Original answers: "
      f"median {oc.median():.2f}, {100*(oc > 1).mean():.0f}% > 1, "
      f"Wilcoxon vs 1: p={wilcoxon(oc - 1).pvalue:.1e}")
print("        (median near 1 => heatmaps are not object-selective; same problem as LLaVA)\n")

# ---- RQ1: correct vs wrong
print("RQ1  OAL correct vs wrong (Mann-Whitney U, rank-biserial r)")
rows = []
for c in conds:
    x = d[d.condition == c]
    a, b = x[x.correct == 1].oal, x[x.correct == 0].oal
    if len(b) >= 3:
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        r = 2 * u / (len(a) * len(b)) - 1   # >0: correct answers have higher OAL
        print(f"  {c:11s} correct n={len(a):3d} mean {a.mean():.2f} | wrong n={len(b):3d} "
              f"mean {b.mean():.2f} | p={p:.1e}  r={r:+.2f}")
    else:
        print(f"  {c:11s} too few wrong answers (n={len(b)})")
    rows.append((c, a.mean(), b.mean() if len(b) else np.nan))

# ---- RQ2 pilot: degradation (paired)
print("\nRQ2  OAL clean vs degraded (paired Wilcoxon) + accuracy on the RANDOM subset")
rnd = d[d.subset == "random"]
for c in ["dark", "blur"]:
    if c in wide:
        pair = wide[["original", c]].dropna()
        p = wilcoxon(pair["original"], pair[c]).pvalue
        acc = lambda k: rnd[rnd.condition == k].correct.mean()
        print(f"  original -> {c:5s}: OAL {pair['original'].mean():.2f} -> {pair[c].mean():.2f} "
              f"(p={p:.1e}) | acc {acc('original'):.3f} -> {acc(c):.3f}")

# ---- RQ3: background swap (paired)
print("\nRQ3  OAL under background swap (paired Wilcoxon)")
for a, b in [("original", "mixed_same"), ("mixed_same", "mixed_rand"), ("original", "mixed_rand")]:
    if a in wide and b in wide:
        pair = wide[[a, b]].dropna()
        print(f"  {a} -> {b}: {pair[a].mean():.2f} -> {pair[b].mean():.2f} "
              f"(p={wilcoxon(pair[a], pair[b]).pvalue:.1e})")

# ---- plot like the LLaVA slide
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
r = pd.DataFrame(rows, columns=["cond", "correct", "wrong"])
x = np.arange(len(r)); wbar = 0.38
fig, ax = plt.subplots(figsize=(6, 3.2))
b1 = ax.bar(x - wbar/2, r.correct, wbar, label="Correct answers", color="#3b7d8c")
b2 = ax.bar(x + wbar/2, r.wrong, wbar, label="Incorrect answers", color="#d0612f")
ax.bar_label(b1, fmt="%.2f", fontsize=8); ax.bar_label(b2, fmt="%.2f", fontsize=8)
ax.axhline(1, ls="--", lw=0.8, color="gray")
ax.set_xticks(x, [c.replace("_", "-").capitalize() for c in r.cond])
ax.set_ylabel("Mean OAL"); ax.set_title("Qwen3-VL-8B: mean OAL by answer correctness")
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
out = path.parent / "oal_by_correctness.png"
fig.savefig(out, dpi=200, bbox_inches="tight"); print(f"\nplot -> {out}")