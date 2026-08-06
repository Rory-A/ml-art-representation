#!/usr/bin/env python3
"""
E2 — Leave-one-artist-out style classification (CLIP ViT-B/32).

Tests whether CLIP style separability survives when the model has never seen
the query artist. Compares LOAO accuracy against E1 full-pool accuracy to
measure how much artist identity silently contributes.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.neighbors import NearestNeighbors

REPO_ROOT = Path(__file__).resolve().parent.parent
EMBEDDINGS_PATH = REPO_ROOT / "embeddings" / "clip_vitb32.npy"
INDEX_PATH = REPO_ROOT / "embeddings" / "clip_vitb32_index.csv"
RESULTS_DIR = REPO_ROOT / "results"
RANDOM_SEED = 42
K_HEADLINE = 5
K_ALT = 3
E1_OVERALL_5NN = 0.8688

# E2 display names: v2 pools Cubism + Analytical + Synthetic under movement=cubism.
MOVEMENT_TO_DISPLAY: dict[str, str] = {
    "abstract-expressionism": "Abstract Expressionism",
    "cubism": "Cubism",
    "impressionism": "Impressionism",
    "surrealism": "Surrealism",
}

MOVEMENT_ORDER = [
    "abstract-expressionism",
    "cubism",
    "impressionism",
    "surrealism",
]


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def movement_to_display(movement: str) -> str:
    return MOVEMENT_TO_DISPLAY.get(movement, movement)


def predict_style_from_neighbors(neighbor_movements: np.ndarray) -> str:
    """Majority vote with deterministic tie-break (identical to E1 protocol)."""
    counts = Counter(neighbor_movements)
    max_count = max(counts.values())
    tied = [movement for movement, count in counts.items() if count == max_count]
    if len(tied) == 1:
        return tied[0]

    closest_movement = neighbor_movements[0]
    if closest_movement in tied:
        return closest_movement

    tied_display = sorted(movement_to_display(m) for m in tied)
    display_to_movement = {movement_to_display(m): m for m in tied}
    return display_to_movement[tied_display[0]]


def knn_full_pool_classification(
    embeddings: np.ndarray,
    movements: np.ndarray,
    k: int,
) -> tuple[np.ndarray, float, dict[str, float]]:
    """Full-pool leave-one-out k-NN (E1 protocol)."""
    n = len(embeddings)
    n_neighbors = min(k + 1, n)
    effective_k = max(1, min(k, n_neighbors - 1))

    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    nn.fit(embeddings)
    _, indices = nn.kneighbors(embeddings)

    predictions = np.empty(n, dtype=object)
    for i in range(n):
        neighbor_idx = indices[i, 1 : effective_k + 1]
        neighbor_movements = movements[neighbor_idx]
        predictions[i] = predict_style_from_neighbors(neighbor_movements)

    overall = float((predictions == movements).mean())
    per_style: dict[str, float] = {}
    for movement in MOVEMENT_ORDER:
        mask = movements == movement
        per_style[movement_to_display(movement)] = float(
            (predictions[mask] == movements[mask]).mean()
        )

    return predictions, overall, per_style


def loao_classification(
    embeddings: np.ndarray,
    movements: np.ndarray,
    artists: np.ndarray,
    k: int,
) -> np.ndarray:
    """Leave-one-artist-out k-NN: held-out artist's works query a pool of the other 31."""
    n = len(embeddings)
    predictions = np.empty(n, dtype=object)
    unique_artists = np.unique(artists)

    for held_out_artist in unique_artists:
        query_mask = artists == held_out_artist
        query_indices = np.where(query_mask)[0]
        pool_indices = np.where(~query_mask)[0]

        pool_embeddings = embeddings[pool_indices]
        effective_k = min(k, len(pool_indices))

        nn = NearestNeighbors(n_neighbors=effective_k, metric="cosine")
        nn.fit(pool_embeddings)
        _, neighbor_positions = nn.kneighbors(embeddings[query_indices])

        for row, q_idx in enumerate(query_indices):
            neighbor_global_idx = pool_indices[neighbor_positions[row, :effective_k]]
            neighbor_movements = movements[neighbor_global_idx]
            predictions[q_idx] = predict_style_from_neighbors(neighbor_movements)

    return predictions


def accuracy_from_predictions(
    predictions: np.ndarray,
    movements: np.ndarray,
) -> tuple[float, dict[str, float]]:
    overall = float((predictions == movements).mean())
    per_style: dict[str, float] = {}
    for movement in MOVEMENT_ORDER:
        mask = movements == movement
        per_style[movement_to_display(movement)] = float(
            (predictions[mask] == movements[mask]).mean()
        )
    return overall, per_style


def confusion_matrix_df(
    true_movements: np.ndarray,
    pred_movements: np.ndarray,
) -> pd.DataFrame:
    display_styles = [movement_to_display(m) for m in MOVEMENT_ORDER]
    matrix = pd.DataFrame(0, index=display_styles, columns=display_styles, dtype=int)
    for true_m, pred_m in zip(true_movements, pred_movements, strict=True):
        matrix.loc[movement_to_display(true_m), movement_to_display(pred_m)] += 1
    return matrix


def per_artist_loao_stats(
    predictions: np.ndarray,
    movements: np.ndarray,
    artists: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for artist in sorted(np.unique(artists)):
        mask = artists == artist
        n_correct = int((predictions[mask] == movements[mask]).sum())
        n_total = int(mask.sum())
        movement = movements[mask][0]
        rows.append(
            {
                "artist": artist,
                "movement": movement_to_display(movement),
                "loao_accuracy": n_correct / n_total,
                "n_correct": n_correct,
                "n_total": n_total,
            }
        )
    return pd.DataFrame(rows)


def per_style_artist_stats(per_artist_df: pd.DataFrame) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for style in [movement_to_display(m) for m in MOVEMENT_ORDER]:
        subset = per_artist_df.loc[per_artist_df["movement"] == style, "loao_accuracy"]
        stats[style] = {
            "mean": float(subset.mean()),
            "std": float(subset.std(ddof=0)),
        }
    return stats


def naming_fix_verdict() -> dict[str, object]:
    return {
        "e1_label": "Analytical Cubism",
        "e2_label": "Cubism",
        "ground_truth_key": "cubism",
        "verdict": "cosmetic",
        "explanation": (
            "Classification and joins use movement slug 'cubism' in manifest and "
            "embeddings index. 'Analytical Cubism' in E1 was only MOVEMENT_TO_DISPLAY "
            "for reports/plots. E2 outputs use 'Cubism'. No load-bearing keys changed."
        ),
        "load_bearing_places_changed": [],
    }


def main() -> None:
    set_seeds()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(f"Missing embeddings: {EMBEDDINGS_PATH}")
    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"Missing index: {INDEX_PATH}")

    embeddings = np.load(EMBEDDINGS_PATH)
    index_df = pd.read_csv(INDEX_PATH)

    if embeddings.shape != (320, 512):
        raise ValueError(f"Expected embedding shape (320, 512), got {embeddings.shape}")
    if len(index_df) != 320:
        raise ValueError(f"Expected 320 rows in index, found {len(index_df)}")

    movements = index_df["movement"].astype(str).to_numpy()
    artists = index_df["artist"].astype(str).to_numpy()
    n_artists = len(np.unique(artists))
    if n_artists != 32:
        raise ValueError(f"Expected 32 artists, found {n_artists}")

    naming = naming_fix_verdict()

    print("E2 — Leave-one-artist-out style classification (CLIP ViT-B/32)")
    print(f"Embeddings: {EMBEDDINGS_PATH} (frozen, not recomputed)")
    print(f"Index: {INDEX_PATH}")
    print()
    print("Step 0 — Naming fix verdict")
    print(f"  E1 display label: {naming['e1_label']}")
    print(f"  E2 display label: {naming['e2_label']}")
    print(f"  Ground-truth key: {naming['ground_truth_key']}")
    print(f"  Verdict: {naming['verdict']} — {naming['explanation']}")
    print()

    # --- Full-pool consistency check (E1 protocol) ---
    print("Step 2 — Full-pool consistency check (recompute E1 protocol in-script) ...")
    full_preds_5, full_overall_5, full_per_style_5 = knn_full_pool_classification(
        embeddings, movements, k=K_HEADLINE
    )
    _, full_overall_3, full_per_style_3 = knn_full_pool_classification(
        embeddings, movements, k=K_ALT
    )
    full_pool_matches_e1 = abs(full_overall_5 - E1_OVERALL_5NN) < 1e-4
    print(f"  k={K_HEADLINE} full-pool overall: {full_overall_5:.4f} "
          f"(E1 reference: {E1_OVERALL_5NN:.4f}, "
          f"{'MATCH' if full_pool_matches_e1 else 'MISMATCH'})")
    for style, acc in full_per_style_5.items():
        print(f"    {style}: {acc:.4f}")
    print()

    # --- LOAO at k=5 (headline) and k=3 ---
    print(f"Step 1 — LOAO protocol ({n_artists} artists × 10 queries, "
          f"310-work reference pool per fold) ...")
    loao_preds_5 = loao_classification(embeddings, movements, artists, k=K_HEADLINE)
    loao_overall_5, loao_per_style_5 = accuracy_from_predictions(loao_preds_5, movements)

    loao_preds_3 = loao_classification(embeddings, movements, artists, k=K_ALT)
    loao_overall_3, loao_per_style_3 = accuracy_from_predictions(loao_preds_3, movements)

    print(f"  LOAO overall (k={K_HEADLINE}): {loao_overall_5:.4f}")
    for style, acc in loao_per_style_5.items():
        print(f"    {style}: {acc:.4f}")
    print(f"  LOAO overall (k={K_ALT}): {loao_overall_3:.4f}")
    for style, acc in loao_per_style_3.items():
        print(f"    {style}: {acc:.4f}")
    print()
    print("  Protocol note: when an artist is held out, their movement has "
          "70 reference works; the other three movements each have 80. "
          "This imbalance is inherent and was not rebalanced.")
    print()

    conf_matrix = confusion_matrix_df(movements, loao_preds_5)
    conf_path = RESULTS_DIR / "e2_confusion_matrix.csv"
    conf_matrix.to_csv(conf_path)

    # --- Per-artist breakdown ---
    per_artist_df = per_artist_loao_stats(loao_preds_5, movements, artists)
    per_artist_path = RESULTS_DIR / "e2_per_artist.csv"
    per_artist_df.to_csv(per_artist_path, index=False)

    artist_stats = per_style_artist_stats(per_artist_df)

    print("Step 3 — Per-artist breakdown")
    for style in [movement_to_display(m) for m in MOVEMENT_ORDER]:
        s = artist_stats[style]
        print(f"  {style}: mean LOAO acc across 8 artists = {s['mean']:.4f}, "
              f"std = {s['std']:.4f}")
    print()
    print("  Surrealism artists (sorted by LOAO accuracy):")
    surrealism_df = per_artist_df.loc[
        per_artist_df["movement"] == "Surrealism"
    ].sort_values("loao_accuracy", ascending=False)
    for _, row in surrealism_df.iterrows():
        print(
            f"    {row['artist']}: {row['loao_accuracy']:.4f} "
            f"({row['n_correct']}/{row['n_total']})"
        )
    print()

    # --- Comparison table ---
    comparison_rows: list[dict[str, object]] = []
    drops: dict[str, float] = {}
    for style in [movement_to_display(m) for m in MOVEMENT_ORDER]:
        full_acc = full_per_style_5[style]
        loao_acc = loao_per_style_5[style]
        drop = full_acc - loao_acc
        drops[style] = drop
        comparison_rows.append(
            {
                "style": style,
                "full_pool_acc": full_acc,
                "loao_acc": loao_acc,
                "drop": drop,
                "loao_mean_across_artists": artist_stats[style]["mean"],
                "loao_std_across_artists": artist_stats[style]["std"],
            }
        )

    overall_drop = full_overall_5 - loao_overall_5
    comparison_rows.append(
        {
            "style": "Overall",
            "full_pool_acc": full_overall_5,
            "loao_acc": loao_overall_5,
            "drop": overall_drop,
            "loao_mean_across_artists": float(per_artist_df["loao_accuracy"].mean()),
            "loao_std_across_artists": float(per_artist_df["loao_accuracy"].std(ddof=0)),
        }
    )

    per_style_path = RESULTS_DIR / "e2_per_style.csv"
    pd.DataFrame(comparison_rows).to_csv(per_style_path, index=False)

    style_only_rows = [r for r in comparison_rows if r["style"] != "Overall"]
    largest_drop_style = max(style_only_rows, key=lambda r: r["drop"])["style"]

    metrics = {
        "description": (
            "Leave-one-artist-out style classification on frozen CLIP ViT-B/32 "
            "embeddings. Each work classified once when its artist is held out."
        ),
        "n_images": 320,
        "n_artists": 32,
        "naming_fix": naming,
        "protocol_note": (
            "When an artist is held out, their movement has 70 reference works; "
            "the other three movements each have 80. Not rebalanced."
        ),
        "full_pool_consistency_check": {
            "e1_reference_overall_k5": E1_OVERALL_5NN,
            "recomputed_overall_k5": full_overall_5,
            "matches_e1": full_pool_matches_e1,
            "recomputed_per_style_k5": full_per_style_5,
        },
        "loao_k5": {
            "overall_accuracy": loao_overall_5,
            "per_style_accuracy": loao_per_style_5,
        },
        "loao_k3": {
            "overall_accuracy": loao_overall_3,
            "per_style_accuracy": loao_per_style_3,
        },
        "full_pool_vs_loao_k5": {
            "overall": {
                "full_pool_acc": full_overall_5,
                "loao_acc": loao_overall_5,
                "drop": overall_drop,
            },
            "per_style": {
                row["style"]: {
                    "full_pool_acc": row["full_pool_acc"],
                    "loao_acc": row["loao_acc"],
                    "drop": row["drop"],
                    "loao_mean_across_artists": row["loao_mean_across_artists"],
                    "loao_std_across_artists": row["loao_std_across_artists"],
                }
                for row in style_only_rows
            },
        },
        "per_style_artist_loao_stats_k5": artist_stats,
        "confusion_matrix_loao_k5": conf_matrix.to_dict(),
    }

    metrics_path = RESULTS_DIR / "e2_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # --- Summary markdown ---
    summary_lines = [
        "# E2 — Leave-one-artist-out style classification (CLIP ViT-B/32)",
        "",
        "Each of 320 works is classified exactly once, when its own artist is "
        "held out of the neighbour pool. Compares against E1 full-pool accuracy "
        "to measure silent artist-identity contribution.",
        "",
        "## Step 0 — Naming fix verdict",
        "",
        f"- E1 display label: **{naming['e1_label']}**",
        f"- E2 display label: **{naming['e2_label']}**",
        f"- Ground-truth key: `{naming['ground_truth_key']}`",
        f"- Verdict: **{naming['verdict']}** — {naming['explanation']}",
        "",
        "## Protocol note",
        "",
        "When an artist is held out, their movement has **70** reference works; "
        "the other three movements each have **80**. This mild imbalance is "
        "inherent to LOAO and was not rebalanced.",
        "",
        "## Full-pool consistency check",
        "",
        f"- Recomputed full-pool k=5 overall: **{full_overall_5:.4f}**",
        f"- E1 reference: **{E1_OVERALL_5NN:.4f}**",
        f"- Match: **{'yes' if full_pool_matches_e1 else 'NO — investigate'}**",
        "",
        "## LOAO results (k=5, headline)",
        "",
        f"- Overall LOAO accuracy: **{loao_overall_5:.4f}**",
        "",
        "### Per-style LOAO accuracy",
        "",
    ]
    for style in [movement_to_display(m) for m in MOVEMENT_ORDER]:
        summary_lines.append(f"- {style}: {loao_per_style_5[style]:.4f}")

    summary_lines.extend(
        [
            "",
            "## LOAO results (k=3)",
            "",
            f"- Overall LOAO accuracy: **{loao_overall_3:.4f}**",
            "",
        ]
    )
    for style in [movement_to_display(m) for m in MOVEMENT_ORDER]:
        summary_lines.append(f"- {style}: {loao_per_style_3[style]:.4f}")

    summary_lines.extend(
        [
            "",
            "## Full-pool vs LOAO comparison (k=5)",
            "",
            "| Style | Full-pool | LOAO | Drop | LOAO mean (artists) | LOAO std (artists) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in comparison_rows:
        summary_lines.append(
            f"| {row['style']} | {row['full_pool_acc']:.4f} | "
            f"{row['loao_acc']:.4f} | {row['drop']:.4f} | "
            f"{row['loao_mean_across_artists']:.4f} | "
            f"{row['loao_std_across_artists']:.4f} |"
        )

    summary_lines.extend(
        [
            "",
            "## Per-style LOAO variance across held-out artists (k=5)",
            "",
            "Std across the 8 held-out artists replaces the pilot's random-seed std. "
            "High std indicates a style held together by artist identity rather than "
            "shared form.",
            "",
        ]
    )
    for style in [movement_to_display(m) for m in MOVEMENT_ORDER]:
        s = artist_stats[style]
        summary_lines.append(f"- {style}: mean={s['mean']:.4f}, std={s['std']:.4f}")

    summary_lines.extend(
        [
            "",
            "## Surrealism artists (sorted by LOAO accuracy)",
            "",
        ]
    )
    for _, row in surrealism_df.iterrows():
        summary_lines.append(
            f"- {row['artist']}: {row['loao_accuracy']:.4f} "
            f"({row['n_correct']}/{row['n_total']})"
        )

    summary_lines.extend(
        [
            "",
            "## LOAO confusion matrix (k=5)",
            "",
            f"Saved to `{conf_path.relative_to(REPO_ROOT)}`.",
            "",
            "## Artifacts",
            "",
            f"- Metrics: `{metrics_path.relative_to(REPO_ROOT)}`",
            f"- Per-artist: `{per_artist_path.relative_to(REPO_ROOT)}`",
            f"- Per-style: `{per_style_path.relative_to(REPO_ROOT)}`",
            f"- Confusion matrix: `{conf_path.relative_to(REPO_ROOT)}`",
        ]
    )

    summary_path = RESULTS_DIR / "e2_summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Full-pool → LOAO drop (k={K_HEADLINE}): "
          f"{full_overall_5:.4f} → {loao_overall_5:.4f} "
          f"(drop {overall_drop:.4f})")
    print(f"Largest per-style drop: {largest_drop_style} "
          f"(drop {drops[largest_drop_style]:.4f})")
    print()
    print(f"Wrote {metrics_path}")
    print(f"Wrote {per_artist_path}")
    print(f"Wrote {per_style_path}")
    print(f"Wrote {conf_path}")
    print(f"Wrote {summary_path}")
    print()
    print("Library versions (reproducibility):")
    print(f"  numpy: {np.__version__}")
    print(f"  pandas: {pd.__version__}")
    print(f"  scikit-learn: {sklearn.__version__}")


if __name__ == "__main__":
    main()
