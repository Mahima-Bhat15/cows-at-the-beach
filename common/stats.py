"""
Shared statistics for all four models (CSE598 Group 11).

One implementation of every test in the proposal, so the four models are
compared with the same definitions. Conventions follow what the ExDark
analyses already use (Sahana's analyze_oal.compare, Kacy's rq2_an):

  * effect size for correct-vs-incorrect OAL: Cliff's delta = 2U/(n1 n2) - 1
    (> 0 means correct answers have HIGHER OAL); AUC = (delta + 1) / 2
  * bootstrap: percentile 95% CIs, B = 2000 (seeded), image-level resampling;
    paired designs resample images, keeping all of an image's conditions together
  * log(OAL + 0.01) wherever a log is needed (OAL can be exactly 0)

CPU only: numpy, pandas, scipy, statsmodels.
"""
import warnings

import numpy as np
import pandas as pd
from scipy import stats

EPS = 0.01
B = 2000


def _rng(seed=0):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ accuracy
def acc_ci(correct, n_boot=B, seed=0):
    """Accuracy with a bootstrap 95% CI. Returns dict(n, accuracy, ci_lo, ci_hi)."""
    c = np.asarray(correct, float); c = c[~np.isnan(c)]
    n = len(c)
    if n == 0:
        return dict(n=0, accuracy=np.nan, ci_lo=np.nan, ci_hi=np.nan)
    bs = c[_rng(seed).integers(0, n, (n_boot, n))].mean(1)
    return dict(n=n, accuracy=c.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5))


def paired_acc_diff(a, b, n_boot=B, seed=0):
    """
    a, b: 0/1 correctness for the SAME images under two conditions.
    Returns diff = acc(a) - acc(b) in points with a paired bootstrap CI and an
    exact McNemar test on the discordant pairs.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
    n = len(a)
    idx = _rng(seed).integers(0, n, (n_boot, n))
    d = (a[idx].mean(1) - b[idx].mean(1)) * 100
    n10, n01 = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    p = stats.binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    return dict(n_pairs=n, diff_pts=(a.mean() - b.mean()) * 100,
                diff_ci_lo=np.percentile(d, 2.5), diff_ci_hi=np.percentile(d, 97.5),
                n_only_a_correct=n10, n_only_b_correct=n01, mcnemar_p=p)


# ------------------------------------------------------------------ RQ1
def compare(x, y, n_boot=B, seed=0, n_cliff_boot=1000):
    """
    OAL of correct (x) vs incorrect (y) answers. Same columns as
    clip_vitb16/analyze_oal.compare / llava rq1_tests.csv, plus auc.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    res = {"n_correct": len(x), "n_incorrect": len(y)}
    if len(x) < 3 or len(y) < 3:
        return res
    U, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    rng = _rng(seed)
    ix = rng.integers(0, len(x), (n_boot, len(x))); iy = rng.integers(0, len(y), (n_boot, len(y)))
    boots = np.median(x[ix], 1) - np.median(y[iy], 1)
    cd_boot = [_auc(x[a], y[b]) * 2 - 1 for a, b in zip(ix[:n_cliff_boot], iy[:n_cliff_boot])]
    res.update({
        "median_correct": np.median(x), "median_incorrect": np.median(y),
        "median_diff": np.median(x) - np.median(y),
        "median_diff_ci_lo": np.percentile(boots, 2.5),
        "median_diff_ci_hi": np.percentile(boots, 97.5),
        "mannwhitney_U": U, "p_value": p,
        "cliffs_delta": 2 * U / (len(x) * len(y)) - 1,
        "cliffs_ci_lo": np.percentile(cd_boot, 2.5), "cliffs_ci_hi": np.percentile(cd_boot, 97.5),
        "auc": U / (len(x) * len(y)),
        "frac_oal_gt1_correct": float((x > 1).mean()),
        "frac_oal_gt1_incorrect": float((y > 1).mean()),
        "wilcoxon_vs1_p_correct": _wil1(x), "wilcoxon_vs1_p_incorrect": _wil1(y),
    })
    return res


def _wil1(x):
    d = np.log(x + EPS) - np.log(1 + EPS)
    return stats.wilcoxon(d).pvalue if np.any(d != 0) else np.nan


def object_selectivity(oal_values):
    """Sanity check of a heatmap method: is OAL > 1 (better than uniform)?"""
    x = np.asarray(oal_values, float); x = x[~np.isnan(x)]
    if len(x) < 3:
        return dict(n=len(x))
    return dict(n=len(x), median_oal=np.median(x), frac_gt1=float((x > 1).mean()), wilcoxon_vs1_p=_wil1(x))


def _auc(r, w):
    n1, n2 = len(r), len(w)
    return (stats.rankdata(np.concatenate([r, w]))[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2)


def stratified_auc(df, keys, val="oal", min_n=3, n_boot=500, seed=0):
    """Kacy's size/class-controlled RQ1 AUC: pooled within-stratum AUC with bootstrap CI."""
    r_ = _rng(seed); st = []
    for _, s in df.groupby(keys, observed=True):
        r, w = s[s.correct == 1][val].dropna().to_numpy(), s[s.correct == 0][val].dropna().to_numpy()
        if len(r) >= min_n and len(w) >= min_n:
            st.append((r, w))
    if not st:
        return dict(strat_auc=np.nan, strat_auc_lo=np.nan, strat_auc_hi=np.nan, n_strata=0)
    pooled = lambda S: sum(_auc(r, w) * len(r) * len(w) for r, w in S) / sum(len(r) * len(w) for r, w in S)
    bs = [pooled([(r_.choice(r, len(r)), r_.choice(w, len(w))) for r, w in st]) for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(strat_auc=pooled(st), strat_auc_lo=lo, strat_auc_hi=hi, n_strata=len(st))


def logistic_ladder(df, oal_col, area_col, extra_terms=(), y_col="correct"):
    """
    Sahana's ladder: y ~ log_oal (+ log_area) (+ class ...). Returns (table, text).
    extra_terms: e.g. ["C(cls)", "C(lighting)"], each added cumulatively.
    """
    import statsmodels.formula.api as smf
    d = df.copy()
    d["log_oal"] = np.log(d[oal_col] + EPS)
    d["log_area"] = np.log(d[area_col].clip(lower=1e-6))
    d["y"] = d[y_col].astype(int)
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["log_oal", "log_area", "y"])
    forms, f = ["y ~ log_oal", "y ~ log_oal + log_area"], "y ~ log_oal + log_area"
    for t in extra_terms:
        f = f + " + " + t; forms.append(f)
    rows, lines = [], []
    for f in forms:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = smf.logit(f, d).fit(disp=0, maxiter=200)
            ci = r.conf_int().loc["log_oal"]
            rows.append(dict(formula=f, coef=r.params["log_oal"], ci_lo=ci[0], ci_hi=ci[1],
                             p=r.pvalues["log_oal"], odds_ratio=np.exp(r.params["log_oal"]),
                             pseudo_r2=r.prsquared, n=int(r.nobs)))
            lines.append(f"{f}\n  log_oal coef={r.params['log_oal']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  "
                         f"p={r.pvalues['log_oal']:.2e}  OR per e-fold OAL={np.exp(r.params['log_oal']):.3f}  "
                         f"pseudo-R2={r.prsquared:.3f}  n={int(r.nobs)}\n")
        except Exception as e:                       # perfect separation, too few errors, ...
            lines.append(f"{f}\n  failed: {e}\n")
    return pd.DataFrame(rows), "\n".join(lines)


# ------------------------------------------------------------------ RQ2 / RQ3 paired OAL
def paired_shift(clean, shifted, n_boot=B, seed=0):
    """
    Same images, two conditions (clean vs degraded, or original vs Mixed-Rand).
    Median paired change, bootstrap CI, Wilcoxon signed-rank, matched-pairs rank-biserial r
    (> 0: OAL went UP under the shift).
    """
    a, b = np.asarray(clean, float), np.asarray(shifted, float)
    ok = ~(np.isnan(a) | np.isnan(b)); d = (b - a)[ok]
    n = len(d)
    if n < 5 or not np.any(d != 0):
        return dict(n_pairs=n)
    idx = _rng(seed).integers(0, n, (n_boot, n))
    bs = np.median(d[idx], 1)
    w = stats.wilcoxon(d)
    nz = d[d != 0]; rk = stats.rankdata(np.abs(nz))
    r = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()
    return dict(n_pairs=n, median_clean=np.median(a[ok]), median_shifted=np.median(b[ok]),
                median_delta=np.median(d), delta_ci_lo=np.percentile(bs, 2.5),
                delta_ci_hi=np.percentile(bs, 97.5), wilcoxon_p=w.pvalue, rank_biserial_r=r)


def severity_trend(wide):
    """
    wide: DataFrame, one row per image, columns ordered by severity (clean, 1, 2, 3).
    Page's L test for a monotone trend in paired data, both directions.
    Returns dict(n, L, p_increasing, p_decreasing).
    """
    w = wide.dropna()
    if len(w) < 5:
        return dict(n=len(w))
    up = stats.page_trend_test(w.to_numpy())
    down = stats.page_trend_test(w.to_numpy()[:, ::-1])
    return dict(n=len(w), page_L=up.statistic, p_increasing=up.pvalue, p_decreasing=down.pvalue)


def drop_predicts_error(df, clean_cond="clean"):
    """
    Proposal RQ2: do larger OAL drops predict errors?
    df long: iid, cond, correct, oal, mask_area, cls. Uses images correct under clean;
    for every degraded condition, y = error under that condition,
    x = log(OAL_shift + eps) - log(OAL_clean + eps) (negative = attribution moved off the object).
    Logistic regression with severity-condition fixed effects, log area and class;
    standard errors clustered by image. Returns (table, text).
    """
    import statsmodels.formula.api as smf
    c = df[df.cond == clean_cond].set_index("iid")
    keep = c.index[c.correct == 1]
    s = df[(df.cond != clean_cond) & df.iid.isin(keep)].copy()
    s["log_oal_change"] = np.log(s.oal + EPS) - np.log(s.iid.map(c.oal) + EPS)
    s["log_area"] = np.log(s.mask_area.clip(lower=1e-6))
    s["error"] = 1 - s.correct.astype(int)
    s = s.replace([np.inf, -np.inf], np.nan).dropna(subset=["log_oal_change", "log_area"])
    rows, lines = [], []
    for f in ["error ~ log_oal_change + C(cond)",
              "error ~ log_oal_change + C(cond) + log_area + C(cls)"]:
        try:
            g = s.groupby("iid").ngroup()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = smf.logit(f, s).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": g})
            ci = r.conf_int().loc["log_oal_change"]
            rows.append(dict(formula=f, coef=r.params["log_oal_change"], ci_lo=ci[0], ci_hi=ci[1],
                             p=r.pvalues["log_oal_change"], odds_ratio=np.exp(r.params["log_oal_change"]),
                             n_obs=int(r.nobs), n_images=s.iid.nunique(), n_errors=int(s.error.sum())))
            lines.append(f"{f}\n  log_oal_change coef={r.params['log_oal_change']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] "
                         f"p={r.pvalues['log_oal_change']:.2e} OR={np.exp(r.params['log_oal_change']):.3f} "
                         f"n_obs={int(r.nobs)} images={s.iid.nunique()} errors={int(s.error.sum())}\n"
                         "  (coef < 0: a bigger DROP in OAL goes with more errors)\n")
        except Exception as e:
            lines.append(f"{f}\n  failed: {e}\n")
    return pd.DataFrame(rows), "\n".join(lines)


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (NaNs kept)."""
    p = np.asarray(pvals, float); out = np.full_like(p, np.nan)
    ok = ~np.isnan(p); q = p[ok]; m = len(q)
    if m == 0:
        return out
    order = np.argsort(q); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * q[i]); adj[i] = min(1.0, run)
    out[ok] = adj
    return out


# ------------------------------------------------------------------ deletion test
def deletion_summary(long, fracs=None):
    """
    long: image_name, method, fraction, logit_drop (random rows: method == 'random', averaged over seeds).
    Same columns as the ViT/LLaVA blur_summary.csv.
    """
    d = long.groupby(["image_name", "method", "fraction"], as_index=False).logit_drop.mean()
    rnd = d[d.method == "random"].set_index(["image_name", "fraction"]).logit_drop
    fracs = sorted(d.fraction.unique()) if fracs is None else fracs
    rows = []
    for m, g in d[d.method != "random"].groupby("method"):
        g = g.set_index(["image_name", "fraction"]).logit_drop
        gain = (g - rnd.reindex(g.index)).dropna()
        row = dict(method=m, mean_logit_drop=g.mean(), random_mean_logit_drop=rnd.reindex(g.index).mean(),
                   mean_gain_over_random=gain.mean())
        at10 = gain.xs(0.10, level="fraction") if 0.10 in fracs else gain
        row["frac_images_beating_random_at_10pct"] = float((at10 > 0).mean())
        if 0.10 in fracs and len(at10) > 5:
            row["wilcoxon_p_at_10pct"] = stats.wilcoxon(at10).pvalue
        for f in fracs:
            row[f"gain_at_{f}"] = gain.xs(f, level="fraction").mean()
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_gain_over_random", ascending=False)


# ------------------------------------------------------------------ context ablation
def context_summary(raw):
    """raw: image_name, ground_truth, lighting, correct_<view>, margin_<view> (LLaVA/ViT/Qwen format)."""
    views = [c[len("correct_"):] for c in raw.columns if c.startswith("correct_")]
    acc = {v: acc_ci(raw[f"correct_{v}"].astype(float)) for v in views}
    rows = [dict(view=v, **acc[v]) for v in views]
    tab = pd.DataFrame(rows)
    if {"correct_full", "correct_obj_only"} <= set(raw.columns):
        full, obj = raw.correct_full.astype(int), raw.correct_obj_only.astype(int)
        tab.attrs["context_needed"] = int(((full == 1) & (obj == 0)).sum())
        tab.attrs["context_misled"] = int(((full == 0) & (obj == 1)).sum())
        tab.attrs["paired_full_vs_obj_only"] = paired_acc_diff(full, obj)
    return tab
