#!/usr/bin/env python3
"""
E1 — Descriptive style-separability metrics on the frozen 320-image dataset (CLIP ViT-B/32).

Measures how well CLIP ViT-B/32 embeddings cluster paintings by style when every
image may act as a neighbour in the full pool. This is a descriptive measure of
clustering in the frozen set, not a generalisation estimate.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
import umap
from PIL import Image
from sklearn.metrics import silhouette_samples
from sklearn.neighbors import NearestNeighbors
from transformers import CLIPModel, CLIPProcessor

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "data" / "paintings-by-style-v2" / "manifest.csv"
EMBEDDINGS_PATH = REPO_ROOT / "embeddings" / "clip_vitb32.npy"
INDEX_PATH = REPO_ROOT / "embeddings" / "clip_vitb32_index.csv"
RESULTS_DIR = REPO_ROOT / "results"
MODEL_ID = "openai/clip-vit-base-patch32"
BATCH_SIZE = 32
RANDOM_SEED = 42
K_HEADLINE = 5
K_SWEEP = [1, 3, 5, 7, 9]
EMBEDDING_TOL = 1e-4

# Display names used in pilot reporting; movement slug is the ground-truth label.
MOVEMENT_TO_DISPLAY: dict[str, str] = {
    "abstract-expressionism": "Abstract Expressionism",
    "cubism": "Analytical Cubism",
    "impressionism": "Impressionism",
    "surrealism": "Surrealism",
}

PILOT_OVERALL_5NN = 0.957
PILOT_PER_STYLE: dict[str, float] = {
    "Analytical Cubism": 1.000,
    "Abstract Expressionism": 0.971,
    "Impressionism": 0.971,
    "Surrealism": 0.886,
}

STYLE_COLORS: dict[str, str] = {
    "Abstract Expressionism": "#e41a1c",
    "Analytical Cubism": "#377eb8",
    "Impressionism": "#4daf4a",
    "Surrealism": "#984ea3",
}


def set_seeds(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


def movement_to_display(movement: str) -> str:
    return MOVEMENT_TO_DISPLAY.get(movement, movement)


def embed_images(
    paths: list[Path],
    model: CLIPModel,
    processor: CLIPProcessor,
    device: torch.device,
) -> np.ndarray:
    embeddings: list[np.ndarray] = []

    for start in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[start : start + BATCH_SIZE]
        images = [Image.open(path).convert("RGB") for path in batch_paths]
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)

        with torch.no_grad():
            features = model.get_image_features(pixel_values=pixel_values)
            if hasattr(features, "pooler_output"):
                batch_emb = features.pooler_output
            else:
                batch_emb = features
            batch_emb = batch_emb / batch_emb.norm(dim=-1, keepdim=True)

        embeddings.append(batch_emb.cpu().numpy().astype(np.float32))

    return np.vstack(embeddings)


def predict_style_from_neighbors(neighbor_movements: np.ndarray) -> str:
    """Majority vote with deterministic tie-break (task protocol)."""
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


def knn_style_classification(
    embeddings: np.ndarray,
    movements: np.ndarray,
    k: int,
) -> tuple[np.ndarray, float, dict[str, float]]:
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
    for movement in np.unique(movements):
        mask = movements == movement
        per_style[movement_to_display(movement)] = float(
            (predictions[mask] == movements[mask]).mean()
        )

    return predictions, overall, per_style


def confusion_matrix_df(
    true_movements: np.ndarray,
    pred_movements: np.ndarray,
) -> pd.DataFrame:
    display_styles = [movement_to_display(m) for m in sorted(MOVEMENT_TO_DISPLAY)]

    matrix = pd.DataFrame(0, index=display_styles, columns=display_styles, dtype=int)
    for true_m, pred_m in zip(true_movements, pred_movements, strict=True):
        true_label = movement_to_display(true_m)
        pred_label = movement_to_display(pred_m)
        matrix.loc[true_label, pred_label] += 1

    return matrix


def compare_to_pilot(value: float, pilot: float) -> str:
    if abs(value - pilot) < 1e-4:
        return "held"
    if value > pilot:
        return "up"
    return "down"


def main() -> None:
    set_seeds()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    if len(manifest) != 320:
        raise ValueError(f"Expected 320 images in manifest, found {len(manifest)}")

    paths = [REPO_ROOT / p for p in manifest["saved_path"]]
    movements = manifest["movement"].astype(str).to_numpy()
    artists = manifest["artist"].astype(str).to_numpy()

    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} image(s), e.g. {missing[0]}")

    print("E1 — Descriptive style-separability (full-pool k-NN, not generalisation)")
    print(f"Dataset: {MANIFEST} ({len(manifest)} images, read-only)")
    print()

    # --- Step 1: Embeddings ---
    previous_embeddings: np.ndarray | None = None
    if EMBEDDINGS_PATH.exists():
        previous_embeddings = np.load(EMBEDDINGS_PATH)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Step 1 — Computing CLIP ViT-B/32 embeddings on {device} ...")

    model = CLIPModel.from_pretrained(MODEL_ID).to(device)
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model.eval()

    emb_matrix = embed_images(paths, model, processor, device)
    emb_matrix = l2_normalize(emb_matrix.astype(np.float32))

    if emb_matrix.shape != (320, 512):
        raise ValueError(f"Expected embedding shape (320, 512), got {emb_matrix.shape}")

    np.save(EMBEDDINGS_PATH, emb_matrix)
    index_df = pd.DataFrame(
        {
            "row": np.arange(len(paths), dtype=int),
            "path": manifest["saved_path"],
            "artist": manifest["artist"],
            "movement": manifest["movement"],
        }
    )
    index_df.to_csv(INDEX_PATH, index=False)

    if previous_embeddings is not None:
        max_diff = float(np.max(np.abs(emb_matrix - previous_embeddings)))
        if max_diff <= EMBEDDING_TOL:
            print(
                f"  Sanity check: recomputed embeddings match previous file "
                f"(max |Δ| = {max_diff:.2e} ≤ {EMBEDDING_TOL})."
            )
        else:
            raise AssertionError(
                f"Recomputed embeddings differ from previous file "
                f"(max |Δ| = {max_diff:.2e} > {EMBEDDING_TOL})."
            )
    else:
        print("  Sanity check: no previous embeddings file (first run).")

    print(f"  Saved {EMBEDDINGS_PATH}")
    print(f"  Saved {INDEX_PATH}")
    print()

    # --- Step 2: Full-pool 5-NN ---
    print(f"Step 2 — Full-pool {K_HEADLINE}-NN style classification (cosine distance) ...")
    preds_5, overall_5, per_style_5 = knn_style_classification(
        emb_matrix, movements, k=K_HEADLINE
    )
    conf_matrix = confusion_matrix_df(movements, preds_5)
    conf_path = RESULTS_DIR / "e1_confusion_matrix.csv"
    conf_matrix.to_csv(conf_path)

    print(f"  Overall accuracy (k={K_HEADLINE}): {overall_5:.4f}")
    for style in sorted(per_style_5):
        print(f"    {style}: {per_style_5[style]:.4f}")
    print("  Chance baseline: 25% (4 balanced classes × 80 images)")
    print("  Majority-class baseline: 25% (balanced classes)")
    print(f"  Confusion matrix saved to {conf_path}")
    print()

    # --- Step 3: k sweep ---
    print("Step 3 — k robustness sweep ...")
    k_sweep_results: dict[str, float] = {}
    for k in K_SWEEP:
        _, acc, _ = knn_style_classification(emb_matrix, movements, k=k)
        k_sweep_results[str(k)] = acc
        marker = "  ← headline" if k == K_HEADLINE else ""
        print(f"  k={k}: {acc:.4f}{marker}")
    print()

    # --- Step 4: Silhouette ---
    print("Step 4 — Silhouette scores (Euclidean on L2-normalised vectors; "
          "same neighbour ordering as cosine) ...")
    sil_samples = silhouette_samples(emb_matrix, movements, metric="euclidean")
    sil_overall = float(sil_samples.mean())
    sil_per_style: dict[str, float] = {}
    for movement in sorted(np.unique(movements)):
        mask = movements == movement
        sil_per_style[movement_to_display(movement)] = float(sil_samples[mask].mean())

    print(f"  Overall mean silhouette: {sil_overall:.4f}")
    for style in sorted(sil_per_style):
        print(f"    {style}: {sil_per_style[style]:.4f}")
    print()

    # --- Step 5: UMAP ---
    print("Step 5 — UMAP visualisation (unsupervised, random_state=42) ...")
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        random_state=RANDOM_SEED,
    )
    umap_coords = reducer.fit_transform(emb_matrix)

    umap_df = pd.DataFrame(
        {
            "row": np.arange(len(umap_coords), dtype=int),
            "umap_x": umap_coords[:, 0],
            "umap_y": umap_coords[:, 1],
            "artist": artists,
            "movement": movements,
        }
    )
    umap_csv_path = RESULTS_DIR / "e1_umap_coords.csv"
    umap_df.to_csv(umap_csv_path, index=False)

    display_labels = [movement_to_display(m) for m in movements]
    fig, ax = plt.subplots(figsize=(10, 8))
    for style in sorted(set(display_labels)):
        mask = np.array(display_labels) == style
        ax.scatter(
            umap_coords[mask, 0],
            umap_coords[mask, 1],
            c=STYLE_COLORS.get(style, "#666666"),
            label=style,
            s=35,
            alpha=0.85,
            edgecolors="white",
            linewidths=0.3,
        )
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("E1 — CLIP ViT-B/32 embeddings (coloured by style)")
    ax.legend(title="Style", loc="best", framealpha=0.9)
    fig.tight_layout()
    umap_png_path = RESULTS_DIR / "e1_umap.png"
    fig.savefig(umap_png_path, dpi=200)
    plt.close(fig)

    print(f"  Saved {umap_csv_path}")
    print(f"  Saved {umap_png_path}")
    print()

    # --- Step 6: Persist results ---
    metrics = {
        "description": (
            "Descriptive full-pool style separability on frozen 320-image dataset; "
            "not a generalisation estimate."
        ),
        "model": MODEL_ID,
        "n_images": 320,
        "knn_5": {
            "overall_accuracy": overall_5,
            "per_style_accuracy": per_style_5,
            "chance_baseline": 0.25,
            "majority_class_baseline": 0.25,
        },
        "confusion_matrix": conf_matrix.to_dict(),
        "k_sweep": {int(k): v for k, v in k_sweep_results.items()},
        "silhouette": {
            "overall_mean": sil_overall,
            "per_style_mean": sil_per_style,
            "metric": "euclidean",
            "note": "On L2-normalised vectors, Euclidean and cosine give the same neighbour ordering.",
        },
        "pilot_comparison": {
            "overall_5nn": {
                "pilot": PILOT_OVERALL_5NN,
                "this_run": overall_5,
                "direction": compare_to_pilot(overall_5, PILOT_OVERALL_5NN),
            },
            "per_style_5nn": {
                style: {
                    "pilot": pilot_val,
                    "this_run": per_style_5[style],
                    "direction": compare_to_pilot(per_style_5[style], pilot_val),
                }
                for style, pilot_val in PILOT_PER_STYLE.items()
            },
        },
    }

    metrics_path = RESULTS_DIR / "e1_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    summary_lines = [
        "# E1 — Style separability (CLIP ViT-B/32, frozen 320-image dataset)",
        "",
        "**Note:** These are descriptive full-pool clustering metrics on the frozen "
        "dataset. They measure how styles separate when every painting may act as a "
        "neighbour; they are **not** a generalisation estimate.",
        "",
        "## 5-NN style classification (cosine distance, k=5)",
        "",
        f"- Overall accuracy: **{overall_5:.4f}**",
        f"- Chance baseline: 25% (4 balanced classes × 80 images)",
        f"- Majority-class baseline: 25%",
        "",
        "### Per-style accuracy",
        "",
    ]
    for style in sorted(per_style_5):
        summary_lines.append(f"- {style}: {per_style_5[style]:.4f}")
    summary_lines.extend(
        [
            "",
            "## k robustness sweep",
            "",
            "| k | accuracy |",
            "|---:|---:|",
        ]
    )
    for k in K_SWEEP:
        marker = " (headline)" if k == K_HEADLINE else ""
        summary_lines.append(f"| {k} | {k_sweep_results[str(k)]:.4f}{marker} |")

    summary_lines.extend(
        [
            "",
            "## Silhouette scores",
            "",
            f"- Overall mean: **{sil_overall:.4f}**",
            "- Metric: Euclidean on L2-normalised 512-d embeddings (same neighbour "
            "ordering as cosine).",
            "",
            "### Per-style mean silhouette",
            "",
        ]
    )
    for style in sorted(sil_per_style):
        summary_lines.append(f"- {style}: {sil_per_style[style]:.4f}")

    summary_lines.extend(
        [
            "",
            "## Pilot comparison (5-NN overall and per-style)",
            "",
            f"- Overall: pilot {PILOT_OVERALL_5NN:.3f} → this run {overall_5:.4f} "
            f"({compare_to_pilot(overall_5, PILOT_OVERALL_5NN)})",
            "",
        ]
    )
    for style in sorted(PILOT_PER_STYLE):
        pilot_val = PILOT_PER_STYLE[style]
        this_val = per_style_5[style]
        direction = compare_to_pilot(this_val, pilot_val)
        summary_lines.append(
            f"- {style}: pilot {pilot_val:.3f} → this run {this_val:.4f} ({direction})"
        )

    summary_lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- Embeddings: `{EMBEDDINGS_PATH.relative_to(REPO_ROOT)}`",
            f"- Index: `{INDEX_PATH.relative_to(REPO_ROOT)}`",
            f"- Metrics: `{metrics_path.relative_to(REPO_ROOT)}`",
            f"- Confusion matrix: `{conf_path.relative_to(REPO_ROOT)}`",
            f"- UMAP coords: `{umap_csv_path.relative_to(REPO_ROOT)}`",
            f"- UMAP figure: `{umap_png_path.relative_to(REPO_ROOT)}`",
        ]
    )

    summary_path = RESULTS_DIR / "e1_summary.md"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(
        "Descriptive full-pool metrics (not generalisation). "
        f"5-NN overall accuracy: {overall_5:.4f}"
    )
    print(
        f"Pilot overall 5-NN: {PILOT_OVERALL_5NN:.3f} → "
        f"{compare_to_pilot(overall_5, PILOT_OVERALL_5NN)}"
    )
    for style in sorted(PILOT_PER_STYLE):
        this_val = per_style_5[style]
        pilot_val = PILOT_PER_STYLE[style]
        print(
            f"  {style}: pilot {pilot_val:.3f} → {this_val:.4f} "
            f"({compare_to_pilot(this_val, pilot_val)})"
        )
    print()
    print(f"Wrote {metrics_path}")
    print(f"Wrote {summary_path}")
    print()
    print("Library versions (reproducibility):")
    print(f"  torch: {torch.__version__}")
    print(f"  transformers: {transformers.__version__}")
    print(f"  umap-learn: {umap.__version__}")
    print(f"  scikit-learn: {sklearn.__version__}")


if __name__ == "__main__":
    main()
