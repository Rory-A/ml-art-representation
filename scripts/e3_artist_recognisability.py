#!/usr/bin/env python3
"""
E3 — Artist-recognisability control (CLIP ViT-B/32).

Tests how strongly CLIP encodes artist identity via full-pool leave-one-out
5-NN artist classification, then cross-tabs per-artist recognisability against
E2 leave-one-artist-out style accuracy to identify artist-memorisation cases.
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
E2_PER_ARTIST_PATH = REPO_ROOT / "results" / "e2_per_artist.csv"
RESULTS_DIR = REPO_ROOT / "results"
RANDOM_SEED = 42
K = 5
N_CLASSES = 32
N_WORKS_PER_ARTIST = 10
CHANCE_BASELINE = 1.0 / N_CLASSES
MAJORITY_CLASS_BASELINE = 1.0 / N_CLASSES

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

MEMORISATION_CASES = ["Joan Miro", "Andre Masson", "Arshile Gorky"]


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def movement_to_display(movement: str) -> str:
    return MOVEMENT_TO_DISPLAY.get(movement, movement)


def predict_artist_from_neighbors(neighbor_artists: np.ndarray) -> str:
    """Majority vote with deterministic tie-break (E3 protocol)."""
    counts = Counter(neighbor_artists)
    max_count = max(counts.values())
    tied = [artist for artist, count in counts.items() if count == max_count]
    if len(tied) == 1:
        return tied[0]

    closest_artist = neighbor_artists[0]
    if closest_artist in tied:
        return closest_artist

    return sorted(tied)[0]


def knn_artist_classification(
    embeddings: np.ndarray,
    artists: np.ndarray,
    k: int,
) -> tuple[np.ndarray, float]:
    """Full-pool leave-one-out k-NN artist classification."""
    n = len(embeddings)
    n_neighbors = min(k + 1, n)
    effective_k = max(1, min(k, n_neighbors - 1))

    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    nn.fit(embeddings)
    _, indices = nn.kneighbors(embeddings)

    predictions = np.empty(n, dtype=object)
    for i in range(n):
        neighbor_idx = indices[i, 1 : effective_k + 1]
        neighbor_artists = artists[neighbor_idx]
        predictions[i] = predict_artist_from_neighbors(neighbor_artists)

    overall = float((predictions == artists).mean())
    return predictions, overall


def per_artist_recognisability_stats(
    predictions: np.ndarray,
    artists: np.ndarray,
    movements: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for artist in sorted(np.unique(artists)):
        mask = artists == artist
        n_correct = int((predictions[mask] == artists[mask]).sum())
        movement = movements[mask][0]
        rows.append(
            {
                "artist": artist,
                "movement": movement_to_display(movement),
                "artist_recognisability": n_correct / N_WORKS_PER_ARTIST,
                "n_correct": n_correct,
            }
        )
    return pd.DataFrame(rows)


def per_movement_recognisability_stats(per_artist_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for movement in [movement_to_display(m) for m in MOVEMENT_ORDER]:
        subset = per_artist_df.loc[per_artist_df["movement"] == movement]
        rows.append(
            {
                "movement": movement,
                "mean_artist_recognisability": float(subset["artist_recognisability"].mean()),
                "n_artists": len(subset),
            }
        )
    return pd.DataFrame(rows)


def memorisation_quadrant(
    join_df: pd.DataFrame,
) -> tuple[pd.DataFrame, float, float]:
    """Artists with high recognisability and low style LOAO (median split)."""
    rec_median = float(join_df["artist_recognisability"].median())
    style_median = float(join_df["style_loao_accuracy"].median())
    mask = (join_df["artist_recognisability"] >= rec_median) & (
        join_df["style_loao_accuracy"] < style_median
    )
    return join_df.loc[mask].sort_values("artist"), rec_median, style_median


def main() -> None:
    set_seeds()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(f"Missing embeddings: {EMBEDDINGS_PATH}")
    if not INDEX_PATH.exists():
        raise FileNotFoundError(f"Missing index: {INDEX_PATH}")
    if not E2_PER_ARTIST_PATH.exists():
        raise FileNotFoundError(f"Missing E2 per-artist results: {E2_PER_ARTIST_PATH}")

    embeddings = np.load(EMBEDDINGS_PATH)
    index_df = pd.read_csv(INDEX_PATH)
    e2_per_artist = pd.read_csv(E2_PER_ARTIST_PATH)

    if embeddings.shape != (320, 512):
        raise ValueError(f"Expected embedding shape (320, 512), got {embeddings.shape}")
    if len(index_df) != 320:
        raise ValueError(f"Expected 320 rows in index, found {len(index_df)}")

    artists = index_df["artist"].astype(str).to_numpy()
    movements = index_df["movement"].astype(str).to_numpy()
    n_artists = len(np.unique(artists))
    if n_artists != N_CLASSES:
        raise ValueError(f"Expected {N_CLASSES} artists, found {n_artists}")

    print("E3 — Artist-recognisability control (CLIP ViT-B/32)")
    print(f"Embeddings: {EMBEDDINGS_PATH} (frozen, not recomputed)")
    print(f"Index: {INDEX_PATH}")
    print()

    # --- Step 1: Artist classification ---
    print(f"Step 1 — Artist classification (full-pool LOO, k={K}) ...")
    predictions, overall_accuracy = knn_artist_classification(embeddings, artists, k=K)
    per_artist_df = per_artist_recognisability_stats(predictions, artists, movements)

    per_artist_path = RESULTS_DIR / "e3_per_artist_recognisability.csv"
    per_artist_df.to_csv(per_artist_path, index=False)

    print(f"  Overall artist-classification accuracy: {overall_accuracy:.4f}")
    print(f"  Chance baseline (1/{N_CLASSES}): {CHANCE_BASELINE:.5f}")
    print(f"  Majority-class baseline (balanced): {MAJORITY_CLASS_BASELINE:.5f}")
    print(f"  Saved {len(per_artist_df)} artists to {per_artist_path}")
    print()

    # --- Step 2: Cross-tab with E2 ---
    print("Step 2 — Artist-recognisability vs E2 style LOAO ...")
    join_df = per_artist_df[["artist", "movement", "artist_recognisability"]].merge(
        e2_per_artist[["artist", "loao_accuracy"]].rename(
            columns={"loao_accuracy": "style_loao_accuracy"}
        ),
        on="artist",
        how="inner",
        validate="one_to_one",
    )
    if len(join_df) != N_CLASSES:
        raise ValueError(f"Expected {N_CLASSES} joined artists, found {len(join_df)}")

    join_path = RESULTS_DIR / "e3_join_e2.csv"
    join_df.to_csv(join_path, index=False)

    pearson_r = float(
        join_df["artist_recognisability"].corr(join_df["style_loao_accuracy"])
    )
    spearman_r = float(
        join_df["artist_recognisability"].corr(
            join_df["style_loao_accuracy"], method="spearman"
        )
    )

    print(f"  Pearson r (recognisability vs style LOAO): {pearson_r:.4f}")
    print(f"  Spearman rho (recognisability vs style LOAO): {spearman_r:.4f}")

    quad_df, rec_median, style_median = memorisation_quadrant(join_df)
    print(
        f"  High-recognisability / low-style quadrant "
        f"(recognisability >= {rec_median:.4f}, style LOAO < {style_median:.4f}):"
    )
    for _, row in quad_df.iterrows():
        print(
            f"    {row['artist']} ({row['movement']}): "
            f"recognisability={row['artist_recognisability']:.4f}, "
            f"style LOAO={row['style_loao_accuracy']:.4f}"
        )
    print()

    print("  Named E2 memorisation cases:")
    for name in MEMORISATION_CASES:
        row = join_df.loc[join_df["artist"] == name].iloc[0]
        in_quad = name in quad_df["artist"].values
        print(
            f"    {name}: recognisability={row['artist_recognisability']:.4f}, "
            f"style LOAO={row['style_loao_accuracy']:.4f}, "
            f"in memorisation quadrant={'yes' if in_quad else 'no'}"
        )
    print()

    # --- Step 3: Per-movement ---
    print("Step 3 — Per-movement artist-recognisability ...")
    per_movement_df = per_movement_recognisability_stats(per_artist_df)
    per_movement_path = RESULTS_DIR / "e3_per_movement.csv"
    per_movement_df.to_csv(per_movement_path, index=False)

    for _, row in per_movement_df.iterrows():
        print(
            f"  {row['movement']}: mean recognisability = "
            f"{row['mean_artist_recognisability']:.4f} "
            f"(n={int(row['n_artists'])} artists)"
        )
    print()

    # --- Step 4: Metrics JSON ---
    metrics = {
        "description": (
            "Artist-recognisability control on frozen CLIP ViT-B/32 embeddings. "
            "Full-pool leave-one-out 5-NN artist classification cross-tabbed "
            "against E2 leave-one-artist-out style accuracy."
        ),
        "n_images": 320,
        "n_artists": N_CLASSES,
        "k_neighbors": K,
        "overall_artist_accuracy": overall_accuracy,
        "baselines": {
            "chance": CHANCE_BASELINE,
            "majority_class_balanced": MAJORITY_CLASS_BASELINE,
        },
        "per_movement_mean_recognisability": {
            row["movement"]: row["mean_artist_recognisability"]
            for _, row in per_movement_df.iterrows()
        },
        "e3_vs_e2_correlation": {
            "pearson_r": pearson_r,
            "spearman_rho": spearman_r,
            "n_artists": N_CLASSES,
        },
        "memorisation_quadrant": {
            "recognisability_median_threshold": rec_median,
            "style_loao_median_threshold": style_median,
            "artists": quad_df.to_dict(orient="records"),
        },
        "named_memorisation_cases": {
            name: join_df.loc[join_df["artist"] == name].iloc[0].to_dict()
            for name in MEMORISATION_CASES
        },
    }

    metrics_path = RESULTS_DIR / "e3_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # --- Summary markdown ---
    miro_masson_gorky_rows = join_df.loc[join_df["artist"].isin(MEMORISATION_CASES)].sort_values(
        "artist"
    )

    summary_lines = [
        "# E3 — Artist-recognisability control (CLIP ViT-B/32)",
        "",
        "Full-pool leave-one-out 5-NN artist classification on frozen embeddings. "
        "Cross-tabbed against E2 leave-one-artist-out style accuracy to test "
        "whether style-collapse artists were carried by artist memorisation.",
        "",
        "## Overall artist-classification accuracy",
        "",
        f"- **{overall_accuracy:.4f}** across 320 works (32 artists × 10 works)",
        f"- Chance baseline (1/32): **{CHANCE_BASELINE:.5f}**",
        f"- Majority-class baseline (balanced 32×10): **{MAJORITY_CLASS_BASELINE:.5f}**",
        "",
        "## Per-movement mean artist-recognisability",
        "",
        "| Movement | Mean recognisability | Artists |",
        "|---|---:|---:|",
    ]
    for _, row in per_movement_df.iterrows():
        summary_lines.append(
            f"| {row['movement']} | {row['mean_artist_recognisability']:.4f} | "
            f"{int(row['n_artists'])} |"
        )

    summary_lines.extend(
        [
            "",
            "## E3 vs E2 correlation (32 artists)",
            "",
            f"- Pearson *r*: **{pearson_r:.4f}**",
            f"- Spearman ρ: **{spearman_r:.4f}**",
            "",
            "A negative correlation indicates that more self-recognisable artists "
            "generalise style less well when held out — the artist-memorisation signature.",
            "",
            "## High-recognisability / low-style quadrant",
            "",
            f"Thresholds: recognisability ≥ {rec_median:.4f} (median), "
            f"style LOAO < {style_median:.4f} (median).",
            "",
        ]
    )
    if len(quad_df) == 0:
        summary_lines.append("*No artists in this quadrant.*")
    else:
        for _, row in quad_df.iterrows():
            summary_lines.append(
                f"- **{row['artist']}** ({row['movement']}): "
                f"recognisability={row['artist_recognisability']:.4f}, "
                f"style LOAO={row['style_loao_accuracy']:.4f}"
            )

    summary_lines.extend(
        [
            "",
            "## Named E2 memorisation cases",
            "",
            "| Artist | Movement | Recognisability (E3) | Style LOAO (E2) |",
            "|---|---|---:|---:|",
        ]
    )
    for _, row in miro_masson_gorky_rows.iterrows():
        summary_lines.append(
            f"| {row['artist']} | {row['movement']} | "
            f"{row['artist_recognisability']:.4f} | {row['style_loao_accuracy']:.4f} |"
        )

    summary_lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Metrics: `{metrics_path.relative_to(REPO_ROOT)}`",
            f"- Per-artist recognisability: `{per_artist_path.relative_to(REPO_ROOT)}`",
            f"- E3–E2 join: `{join_path.relative_to(REPO_ROOT)}`",
            f"- Per-movement: `{per_movement_path.relative_to(REPO_ROOT)}`",
        ]
    )

    summary_path = RESULTS_DIR / "e3_summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("Step 4 — Outputs written:")
    print(f"  {metrics_path}")
    print(f"  {per_artist_path}")
    print(f"  {join_path}")
    print(f"  {per_movement_path}")
    print(f"  {summary_path}")
    print()
    print("Library versions (reproducibility):")
    print(f"  numpy: {np.__version__}")
    print(f"  pandas: {pd.__version__}")
    print(f"  scikit-learn: {sklearn.__version__}")
    print()

    miro_in = "Joan Miro" in quad_df["artist"].values
    masson_in = "Andre Masson" in quad_df["artist"].values
    gorky_in = "Arshile Gorky" in quad_df["artist"].values
    all_in = miro_in and masson_in and gorky_in
    verdict = (
        f"E3-vs-E2 Pearson r={pearson_r:.4f}, Spearman rho={spearman_r:.4f}; "
        f"Miró/Masson/Gorky in high-recognisability/low-style quadrant: "
        f"{'yes' if all_in else 'no'} "
        f"(Miró={'yes' if miro_in else 'no'}, "
        f"Masson={'yes' if masson_in else 'no'}, "
        f"Gorky={'yes' if gorky_in else 'no'})"
    )
    print(verdict)


if __name__ == "__main__":
    main()
