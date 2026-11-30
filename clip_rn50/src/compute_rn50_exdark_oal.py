#!/usr/bin/env python3
"""Compute RN50 ExDark OAL and the RQ1 correct-versus-incorrect test."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import exdark_rn50_common as C


def compare(correct, incorrect, n_boot=2000, seed=0):
    x = np.asarray(correct, dtype=float)
    y = np.asarray(incorrect, dtype=float)
    x, y = x[np.isfinite(x)], y[np.isfinite(y)]
    result = {"n_correct": len(x), "n_incorrect": len(y)}
    if len(x) < 3 or len(y) < 3:
        return result
    test = stats.mannwhitneyu(x, y, alternative="two-sided")
    rng = np.random.default_rng(seed)
    boot = np.array(
        [
            np.median(rng.choice(x, len(x))) - np.median(rng.choice(y, len(y)))
            for _ in range(n_boot)
        ]
    )
    result.update(
        {
            "median_correct": float(np.median(x)),
            "median_incorrect": float(np.median(y)),
            "median_diff": float(np.median(x) - np.median(y)),
            "median_diff_ci_lo": float(np.quantile(boot, 0.025)),
            "median_diff_ci_hi": float(np.quantile(boot, 0.975)),
            "mannwhitney_U": float(test.statistic),
            "p_value": float(test.pvalue),
            "cliffs_delta": float(2 * test.statistic / (len(x) * len(y)) - 1),
            "frac_oal_gt1_correct": float((x > 1).mean()),
            "frac_oal_gt1_incorrect": float((y > 1).mean()),
        }
    )
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=C.DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    maps = np.load(args.run_dir / "maps.npz", allow_pickle=True)
    mask_path = C.CROPPED_MASK_DIR / "testing_masks.npz"
    stats_path = C.CROPPED_MASK_DIR / "testing_mask_stats.csv"
    if not mask_path.is_file() or not stats_path.is_file():
        raise FileNotFoundError(
            "Missing cropped ExDark masks. Run clip_vitb16/make_cropped_masks.py "
            "once in the shared ExDark project."
        )

    mask_data = np.load(mask_path)
    mask_position = {
        image_id: index
        for index, image_id in enumerate(mask_data["image_id"].astype(str))
    }
    ids = maps["image_id"].astype(str)
    missing = [image_id for image_id in ids if image_id not in mask_position]
    if missing:
        raise RuntimeError(f"{len(missing)} RN50 images have no cropped mask")
    selection = np.array([mask_position[image_id] for image_id in ids])
    target_masks = mask_data["target"][selection].astype(np.float32) / 255.0
    all_masks = mask_data["all_objects"][selection].astype(np.float32) / 255.0

    names = maps["image_name"].astype(str)
    predicted = [C.CLASS_NAMES[index] for index in maps["pred_idx"]]
    targets = [C.CLASS_NAMES[index] for index in maps["target_idx"]]
    output = pd.DataFrame(
        {
            "image_name": names,
            "image_id": ids,
            "ground_truth": targets,
            "prediction": predicted,
        }
    )
    output["correct"] = output["ground_truth"] == output["prediction"]
    logits = maps["logits"]
    output["pred_logit"] = logits[np.arange(len(output)), maps["pred_idx"]]
    output["target_logit"] = logits[np.arange(len(output)), maps["target_idx"]]

    for which in ("pred", "target"):
        heatmaps = C.upsample_maps(maps[f"gradcam_RN50__{which}"])
        oal, inside = [], []
        for heatmap, mask in zip(heatmaps, target_masks):
            attr_inside, _area, score = C.oal_stats(heatmap, mask)
            inside.append(attr_inside)
            oal.append(score)
        output[f"oal_gradcam_RN50_{which}"] = oal
        output[f"attrin_gradcam_RN50_{which}"] = inside
        if which == "pred":
            output["attrin_allobj_gradcam_RN50"] = [
                C.oal_stats(heatmap, mask)[0]
                for heatmap, mask in zip(heatmaps, all_masks)
            ]

    metadata = pd.read_csv(C.IMAGE_CSV).set_index("image_name")
    keep = [
        column
        for column in [
            "lighting",
            "environment",
            "n_target_objects",
            "n_valid_objects",
            "image_width",
            "image_height",
        ]
        if column in metadata.columns
    ]
    output = output.merge(
        metadata[keep], left_on="image_name", right_index=True, how="left"
    )
    mask_stats = pd.read_csv(stats_path)
    output = output.merge(
        mask_stats.drop(columns=["image_id"], errors="ignore"),
        on="image_name",
        how="left",
    )
    output.to_csv(args.run_dir / "oal_table.csv", index=False)

    usable = output[
        ~output["no_target_box"].fillna(True)
        & ~output["target_cropped_out"].fillna(True)
    ].copy()
    strict = usable[usable["target_crop_survival"] >= 0.5]
    test_rows = []
    for which in ("pred", "target"):
        column = f"oal_gradcam_RN50_{which}"
        for subset_name, subset in (("usable", usable), ("survival>=0.5", strict)):
            test_rows.append(
                {
                    "map_for": which,
                    "subset": subset_name,
                    **compare(
                        subset.loc[subset["correct"], column],
                        subset.loc[~subset["correct"], column],
                    ),
                }
            )
    tests = pd.DataFrame(test_rows)
    tests.to_csv(args.run_dir / "rq1_tests.csv", index=False)

    summary = (
        usable.groupby("correct")["oal_gradcam_RN50_pred"]
        .agg(["count", "mean", "median", "std"])
        .reset_index()
        .rename(columns={"count": "n"})
    )
    summary["sem"] = summary["std"] / np.sqrt(summary["n"])
    summary.to_csv(args.run_dir / "oal_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    correct_values = usable.loc[usable["correct"], "oal_gradcam_RN50_pred"].dropna()
    incorrect_values = usable.loc[~usable["correct"], "oal_gradcam_RN50_pred"].dropna()
    ax.violinplot(
        [np.log10(correct_values + 0.01), np.log10(incorrect_values + 0.01)],
        showmedians=True,
    )
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_xticks(
        [1, 2],
        [f"Correct\n(n={len(correct_values)})", f"Incorrect\n(n={len(incorrect_values)})"],
    )
    ax.set_ylabel("log10 OAL (0 = attribution proportional to area)")
    ax.set_title("CLIP RN50 on ExDark: Grad-CAM OAL by correctness")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.run_dir / "fig_rq1_violin.png", dpi=200)
    plt.close(fig)

    print(f"Wrote RN50 OAL for {len(output)} images ({len(usable)} usable)")
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
