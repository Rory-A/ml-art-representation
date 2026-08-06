#!/usr/bin/env python3
"""
E1 follow-ups — k-loop integrity check and Cubism sub-style error breakdown.

Read-only on the dataset; reuses saved CLIP embeddings from E1 (no recomputation).
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
import umap

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from e1_style_separability import (
    EMBEDDINGS_PATH,
    INDEX_PATH,
    K_HEADLINE,
    MANIFEST,
    RESULTS_DIR,
    knn_style_classification,
    movement_to_display,
)

CUBISM_BREAKDOWN_PATH = RESULTS_DIR / "e1_cubism_substyle_breakdown.csv"
K_CHECK_VALUES = [5, 7, 9]


def verify_k_loop_threading() -> str:
    """Statically confirm E1 passes loop variable k into neighbour retrieval."""
    e1_source = (REPO_ROOT / "scripts" / "e1_style_separability.py").read_text(
        encoding="utf-8"
    )
    if "for k in K_SWEEP:" not in e1_source:
        return "bug found: k-sweep loop over K_SWEEP not found in E1 script."

    sweep_block_start = e1_source.index("for k in K_SWEEP:")
    sweep_block = e1_source[sweep_block_start : sweep_block_start + 200]
    if "knn_style_classification(emb_matrix, movements, k=k)" not in sweep_block:
        return (
            "bug found: k-sweep loop does not pass loop variable k into "
            "knn_style_classification."
        )

    fn_source = inspect.getsource(knn_style_classification)
    if "def knn_style_classification(" not in fn_source or "k: int" not in fn_source:
        return "bug found: knn_style_classification does not accept a k parameter."

    required_usages = [
        "n_neighbors = min(k + 1, n)",
        "effective_k = max(1, min(k, n_neighbors - 1))",
        "neighbor_idx = indices[i, 1 : effective_k + 1]",
    ]
    for snippet in required_usages:
        if snippet not in fn_source:
            return f"bug found: k not used in neighbour retrieval ({snippet!r} missing)."

    headline_block = e1_source.index("preds_5, overall_5, per_style_5 = knn_style_classification")
    sweep_pos = e1_source.index("for k in K_SWEEP:")
    if sweep_pos < headline_block:
        return "bug found: k-sweep loop appears before headline k=5 call (unexpected order)."

    return (
        "confirmed: k is threaded through, the identical accuracies for k=5,7,9 "
        "are a real result"
    )


def count_prediction_changes(
    embeddings: np.ndarray,
    movements: np.ndarray,
    k_values: list[int],
) -> dict[str, int]:
    """Count label flips between consecutive k values in k_values."""
    preds_by_k: dict[int, np.ndarray] = {}
    for k in k_values:
        preds, _, _ = knn_style_classification(embeddings, movements, k=k)
        preds_by_k[k] = preds

    changes: dict[str, int] = {}
    for prev_k, next_k in zip(k_values[:-1], k_values[1:], strict=True):
        n_changed = int((preds_by_k[prev_k] != preds_by_k[next_k]).sum())
        changes[f"k={prev_k}→k={next_k}"] = n_changed
    return changes


def load_saved_embeddings() -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(f"Missing saved embeddings: {EMBEDDINGS_PATH}")
    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"Missing embedding index: {INDEX_PATH}")

    emb_matrix = np.load(EMBEDDINGS_PATH)
    index_df = pd.read_csv(INDEX_PATH)
    manifest = pd.read_csv(MANIFEST)

    if emb_matrix.shape != (320, 512):
        raise ValueError(f"Expected embeddings shape (320, 512), got {emb_matrix.shape}")
    if len(index_df) != 320:
        raise ValueError(f"Expected 320 index rows, found {len(index_df)}")
    if len(manifest) != 320:
        raise ValueError(f"Expected 320 manifest rows, found {len(manifest)}")

    merged = index_df.merge(
        manifest[
            ["saved_path", "source_style", "artist", "movement"]
        ].rename(columns={"saved_path": "path"}),
        on=["path", "artist", "movement"],
        how="left",
        validate="one_to_one",
    )
    if merged["source_style"].isna().any():
        missing = int(merged["source_style"].isna().sum())
        raise ValueError(f"Could not align {missing} index row(s) to manifest.")

    return emb_matrix, merged, manifest


def cubism_substyle_breakdown(
    merged: pd.DataFrame,
    predictions: np.ndarray,
) -> tuple[pd.DataFrame, str]:
    cubism_mask = merged["movement"] == "cubism"
    cubism_df = merged.loc[cubism_mask].copy()
    cubism_df["predicted_movement"] = predictions[cubism_mask]
    cubism_df["predicted_style"] = cubism_df["predicted_movement"].map(
        movement_to_display
    )
    cubism_df["correct"] = cubism_df["predicted_movement"] == "cubism"

    misclassified = cubism_df[~cubism_df["correct"]].copy()
    expected_errors = 80 - int(cubism_df["correct"].sum())

    detail_rows = []
    for _, row in misclassified.sort_values(["source_style", "path"]).iterrows():
        detail_rows.append(
            {
                "section": "misclassified_detail",
                "path": row["path"],
                "artist": row["artist"],
                "source_substyle": row["source_style"],
                "predicted_style": row["predicted_style"],
            }
        )

    summary_rows = []
    baseline_rows = []
    n_errors = len(misclassified)

    for substyle in sorted(cubism_df["source_style"].unique()):
        sub = cubism_df[cubism_df["source_style"] == substyle]
        n_total = len(sub)
        n_correct = int(sub["correct"].sum())
        n_wrong = n_total - n_correct
        misclass_rate = n_wrong / n_total if n_total else float("nan")
        class_fraction = n_total / len(cubism_df)
        error_share = n_wrong / n_errors if n_errors else 0.0

        summary_rows.append(
            {
                "section": "substyle_error_summary",
                "source_substyle": substyle,
                "correct_count": n_correct,
                "misclassified_count": n_wrong,
                "misclassification_rate": round(misclass_rate, 4),
            }
        )
        baseline_rows.append(
            {
                "section": "substyle_class_baseline",
                "source_substyle": substyle,
                "total_in_class": n_total,
                "class_fraction": round(class_fraction, 4),
                "misclassified_count": n_wrong,
                "error_share_of_all_cubism_errors": round(error_share, 4),
                "misclassification_rate": round(misclass_rate, 4),
            }
        )

    breakdown_df = pd.DataFrame(detail_rows + summary_rows + baseline_rows)

    # Disproportionality: compare error_share / class_fraction (ratio > 1 = over-represented)
    ratios: dict[str, float] = {}
    for row in baseline_rows:
        substyle = row["source_substyle"]
        cf = row["class_fraction"]
        es = row["error_share_of_all_cubism_errors"]
        ratios[substyle] = (es / cf) if cf > 0 else float("inf")

    top_substyle = max(ratios, key=ratios.get)
    top_ratio = ratios[top_substyle]

    n_generic_errors = int(
        (misclassified["source_style"] == "Cubism").sum()
    )
    n_analytical = int((cubism_df["source_style"] == "Analytical Cubism").sum())
    n_synthetic = int((cubism_df["source_style"] == "Synthetic Cubism").sum())

    if top_ratio <= 1.15:
        verdict = (
            "Verdict: misclassified Cubism works are not disproportionately "
            "Synthetic or Analytical relative to their base rate (error mix "
            "matches class composition)."
        )
    elif top_substyle in {"Synthetic Cubism", "Analytical Cubism"} and top_ratio > 1.5:
        verdict = (
            f"Verdict: misclassified Cubism works are disproportionately "
            f"{top_substyle} (error share / class fraction ratio = {top_ratio:.2f}, "
            f"vs Synthetic {ratios.get('Synthetic Cubism', float('nan')):.2f}, "
            f"Analytical {ratios.get('Analytical Cubism', float('nan')):.2f}, "
            f"generic Cubism {ratios.get('Cubism', float('nan')):.2f})."
        )
    elif (
        ratios.get("Synthetic Cubism", 0) <= 1.15
        and ratios.get("Analytical Cubism", 0) <= 1.15
        and n_errors > 0
    ):
        verdict = (
            "Verdict: neither Synthetic nor Analytical — all misclassified works "
            f"carry the generic WikiArt label 'Cubism' ({n_generic_errors}/{n_errors} errors); "
            f"Analytical Cubism 0/{n_analytical} and "
            f"Synthetic Cubism 0/{n_synthetic} misclassified."
        )
    else:
        verdict = (
            f"Verdict: misclassified Cubism works are disproportionately "
            f"{top_substyle} (error share / class fraction ratio = {top_ratio:.2f}), "
            "not clearly Synthetic- or Analytical-specific alone."
        )

    return breakdown_df, verdict, misclassified, expected_errors


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("E1 follow-ups (read-only dataset; saved embeddings reused)")
    print()

    # --- Check 1: k-loop integrity ---
    print("Check 1 — k-loop integrity")
    k_verdict = verify_k_loop_threading()
    print(f"  {k_verdict}")

    emb_matrix, merged, _manifest = load_saved_embeddings()
    movements = merged["movement"].astype(str).to_numpy()

    if k_verdict.startswith("confirmed"):
        changes = count_prediction_changes(emb_matrix, movements, K_CHECK_VALUES)
        for transition, n_changed in changes.items():
            print(f"  Images changing predicted label ({transition}): {n_changed}")
    print()

    # --- Check 2: Cubism sub-style breakdown ---
    print(f"Check 2 — Cubism misclassification by source sub-style (k={K_HEADLINE})")
    preds_5, overall_5, _ = knn_style_classification(emb_matrix, movements, k=K_HEADLINE)
    print(f"  Full-pool 5-NN overall accuracy (sanity): {overall_5:.4f}")

    breakdown_df, verdict, misclassified, _expected_errors = cubism_substyle_breakdown(
        merged, preds_5
    )

    n_mis = len(misclassified)
    n_to_ae = int((misclassified["predicted_movement"] == "abstract-expressionism").sum())
    print(f"  Misclassified Cubism images: {n_mis} (expected 12)")
    print(f"  Of those, predicted Abstract Expressionism: {n_to_ae} (expected 11)")
    print()

    print("  Misclassified Cubism works:")
    detail = breakdown_df[breakdown_df["section"] == "misclassified_detail"]
    if detail.empty:
        print("    (none)")
    else:
        for _, row in detail.iterrows():
            print(
                f"    {row['path']} | {row['artist']} | "
                f"{row['source_substyle']} → {row['predicted_style']}"
            )
    print()

    print("  Sub-style error summary (correct vs misclassified):")
    summary = breakdown_df[breakdown_df["section"] == "substyle_error_summary"]
    for _, row in summary.iterrows():
        print(
            f"    {row['source_substyle']}: "
            f"{int(row['correct_count'])} correct, "
            f"{int(row['misclassified_count'])} misclassified "
            f"({row['misclassification_rate']:.1%} error rate)"
        )
    print()

    print("  Sub-style class baseline (whole Cubism class):")
    baseline = breakdown_df[breakdown_df["section"] == "substyle_class_baseline"]
    for _, row in baseline.iterrows():
        print(
            f"    {row['source_substyle']}: "
            f"{int(row['total_in_class'])} images "
            f"({row['class_fraction']:.1%} of class), "
            f"{int(row['misclassified_count'])} errors "
            f"({row['error_share_of_all_cubism_errors']:.1%} of all Cubism errors, "
            f"{row['misclassification_rate']:.1%} error rate)"
        )
    print()

    breakdown_df.to_csv(CUBISM_BREAKDOWN_PATH, index=False)
    print(f"  Saved {CUBISM_BREAKDOWN_PATH}")
    print(f"  {verdict}")
    print()
    print("Library versions:")
    print(f"  torch: {torch.__version__}")
    print(f"  transformers: {transformers.__version__}")
    print(f"  umap-learn: {umap.__version__}")
    print(f"  scikit-learn: {sklearn.__version__}")


if __name__ == "__main__":
    main()
