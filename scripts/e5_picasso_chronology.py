#!/usr/bin/env python3
"""
E5 — Picasso chronology metric (CLIP ViT-B/32, frozen pipeline).

Reproduces the pilot finding that CLIP-nearest neighbours are closer in creation
year than random neighbours on the 1081-painting Picasso corpus (1890–1973).
Reports tightened statistics with a 1000-draw random baseline.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
from sklearn.neighbors import NearestNeighbors
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

REPO_ROOT = Path(__file__).resolve().parent.parent
PAINTINGS_CSV = REPO_ROOT / "data" / "paintings.csv"
PAINTINGS_DIR = REPO_ROOT / "data" / "paintings"
EMBEDDINGS_DIR = REPO_ROOT / "embeddings"
RESULTS_DIR = REPO_ROOT / "results"

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
DINO_MODEL_ID = "facebook/dinov2-base"
BATCH_SIZE = 32
RANDOM_SEED = 42
K_VALUES = [3, 5, 10, 20]
K_DISTRIBUTION = 10
N_RANDOM_DRAWS = 1000
PILOT_PCT_REDUCTION_RANGE = (40.0, 50.0)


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


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_corpus() -> pd.DataFrame:
    meta = pd.read_csv(PAINTINGS_CSV)
    if len(meta) != 1081:
        raise ValueError(f"Expected 1081 paintings in CSV, found {len(meta)}")

    records: list[dict[str, object]] = []
    for row_idx, row in meta.iterrows():
        path = PAINTINGS_DIR / row["filename"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}")
        records.append(
            {
                "row": int(row_idx),
                "path": str(path.relative_to(REPO_ROOT)),
                "year": int(row["year"]),
            }
        )

    corpus = pd.DataFrame(records)
    years = corpus["year"].to_numpy()
    return corpus


def embed_clip(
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

    return l2_normalize(np.vstack(embeddings))


def embed_dinov2(paths: list[Path], device: torch.device) -> np.ndarray:
    processor = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    model = AutoModel.from_pretrained(DINO_MODEL_ID).to(device)
    model.eval()

    embeddings: list[np.ndarray] = []
    for start in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[start : start + BATCH_SIZE]
        images = [Image.open(path).convert("RGB") for path in batch_paths]
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)
            batch_emb = outputs.last_hidden_state[:, 0]
            batch_emb = batch_emb / batch_emb.norm(dim=-1, keepdim=True)

        embeddings.append(batch_emb.cpu().numpy().astype(np.float32))

    return l2_normalize(np.vstack(embeddings))


def save_embeddings(
    emb_matrix: np.ndarray,
    corpus: pd.DataFrame,
    emb_path: Path,
    index_path: Path,
) -> None:
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb_matrix)
    index_df = corpus[["row", "path", "year"]].copy()
    index_df.to_csv(index_path, index=False)


def clip_neighbor_gaps(
    embeddings: np.ndarray,
    years: np.ndarray,
    k: int,
) -> tuple[float, np.ndarray]:
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine")
    nn.fit(embeddings)
    _, indices = nn.kneighbors(embeddings)
    neighbor_idx = indices[:, 1 : k + 1]
    gaps = np.abs(years[:, None] - years[neighbor_idx])
    per_painting = gaps.mean(axis=1)
    return float(per_painting.mean()), per_painting


def random_neighbor_gaps_one_draw(
    years: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray]:
    n = len(years)
    all_idx = np.arange(n)
    per_painting = np.empty(n, dtype=np.float64)
    for i in range(n):
        pool = np.delete(all_idx, i)
        neighbors = rng.choice(pool, size=k, replace=False)
        per_painting[i] = np.abs(years[i] - years[neighbors]).mean()
    return float(per_painting.mean()), per_painting


def random_baseline_distribution(
    years: np.ndarray,
    k: int,
    n_draws: int = N_RANDOM_DRAWS,
    seed_offset: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    global_means = np.empty(n_draws, dtype=np.float64)
    per_painting_accum = np.zeros(len(years), dtype=np.float64)

    for draw in range(n_draws):
        rng = np.random.default_rng(RANDOM_SEED + seed_offset + draw)
        global_mean, per_painting = random_neighbor_gaps_one_draw(years, k, rng)
        global_means[draw] = global_mean
        per_painting_accum += per_painting

    per_painting_mean = per_painting_accum / n_draws
    return global_means, per_painting_mean, np.array([global_means.mean(), global_means.std()])


def significance_stats(
    clip_mean: float,
    random_global_means: np.ndarray,
) -> dict[str, float]:
    random_mean = float(random_global_means.mean())
    random_std = float(random_global_means.std(ddof=0))
    if random_std == 0:
        z_score = float("inf") if clip_mean < random_mean else 0.0
    else:
        z_score = (clip_mean - random_mean) / random_std
    empirical_p = float(np.mean(random_global_means <= clip_mean))
    return {
        "z_score": float(z_score),
        "empirical_p_value": empirical_p,
    }


def pct_reduction(clip_mean: float, random_mean: float) -> float:
    if random_mean == 0:
        return 0.0
    return float(100.0 * (1.0 - clip_mean / random_mean))


def evaluate_backbone(
    embeddings: np.ndarray,
    years: np.ndarray,
    seed_offset: int,
) -> dict[str, dict[str, float]]:
    results: dict[str, dict[str, float]] = {}
    for k in K_VALUES:
        clip_mean, _ = clip_neighbor_gaps(embeddings, years, k)
        random_globals, _, _ = random_baseline_distribution(
            years, k, seed_offset=seed_offset + k * 10_000
        )
        random_mean = float(random_globals.mean())
        random_std = float(random_globals.std(ddof=0))
        sig = significance_stats(clip_mean, random_globals)
        results[str(k)] = {
            "knn_mean_year_gap": clip_mean,
            "random_mean_year_gap": random_mean,
            "random_std_year_gap": random_std,
            "pct_reduction": pct_reduction(clip_mean, random_mean),
            **sig,
        }
    return results


def write_distributions_csv(
    embeddings: np.ndarray,
    years: np.ndarray,
    corpus: pd.DataFrame,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    _, clip_per_painting = clip_neighbor_gaps(embeddings, years, K_DISTRIBUTION)
    _, random_per_painting, _ = random_baseline_distribution(
        years,
        K_DISTRIBUTION,
        seed_offset=K_DISTRIBUTION * 10_000,
    )

    dist_df = pd.DataFrame(
        {
            "painting_row": corpus["row"].astype(int),
            "clip_gap": clip_per_painting,
            "random_gap": random_per_painting,
        }
    )
    out_path = RESULTS_DIR / "e5_yeargap_distributions.csv"
    dist_df.to_csv(out_path, index=False)
    return out_path


def verdict_line(per_k: dict[str, dict[str, float]]) -> str:
    reductions = [per_k[str(k)]["pct_reduction"] for k in K_VALUES]
    p_values = [per_k[str(k)]["empirical_p_value"] for k in K_VALUES]
    mean_reduction = float(np.mean(reductions))
    in_pilot_range = PILOT_PCT_REDUCTION_RANGE[0] <= mean_reduction <= PILOT_PCT_REDUCTION_RANGE[1]
    all_significant = all(p < 0.05 for p in p_values)

    if in_pilot_range and all_significant:
        return (
            f"The pilot's 40–50% reduction **reproduces** (mean across k: "
            f"{mean_reduction:.1f}%) and is **statistically significant** "
            f"(empirical p < 0.05 for all k) against the 1000-draw random baseline."
        )
    if in_pilot_range:
        return (
            f"The pilot's 40–50% reduction **reproduces** (mean across k: "
            f"{mean_reduction:.1f}%), but significance is mixed across k values."
        )
    if all_significant:
        return (
            f"CLIP neighbours are significantly closer in year than random "
            f"(p < 0.05 for all k), but the mean reduction ({mean_reduction:.1f}%) "
            f"falls outside the pilot's 40–50% band."
        )
    return (
        f"The chronology signal is weaker than the pilot: mean reduction "
        f"{mean_reduction:.1f}% across k; review per-k table."
    )


def write_summary_md(
    metrics: dict[str, object],
    clip_per_k: dict[str, dict[str, float]],
    dino_per_k: dict[str, dict[str, float]] | None,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# E5 — Picasso chronology metric (CLIP ViT-B/32)",
        "",
        "1081-painting Picasso corpus with year annotations (1890–1973). "
        "Measures mean absolute creation-year gap between each painting and its "
        "k nearest CLIP neighbours (cosine distance), compared to a 1000-draw "
        "random-neighbour baseline.",
        "",
        "**Caveat:** This metric conflates chronology with subject matter; we report "
        "the signal as real-but-entangled (see paper limitations).",
        "",
        f"- Corpus size: **{metrics['n_paintings']}** paintings",
        f"- Year range: **{metrics['year_range'][0]}–{metrics['year_range'][1]}**",
        f"- Model: `{metrics['model']}`",
        "",
        "## Per-k results (CLIP ViT-B/32)",
        "",
        "| k | CLIP gap | Random mean | Random std | % reduction | z-score | p-value |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for k in K_VALUES:
        row = clip_per_k[str(k)]
        lines.append(
            f"| {k} | {row['knn_mean_year_gap']:.2f} | "
            f"{row['random_mean_year_gap']:.2f} | {row['random_std_year_gap']:.3f} | "
            f"{row['pct_reduction']:.1f} | {row['z_score']:.2f} | "
            f"{row['empirical_p_value']:.4f} |"
        )

    lines.extend(["", "## Verdict", "", verdict_line(clip_per_k)])

    if dino_per_k is not None:
        lines.extend(
            [
                "",
                "## Secondary: DINOv2 ViT-B/14 (vision-only)",
                "",
                "| k | DINO gap | Random mean | Random std | % reduction | z-score | p-value |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for k in K_VALUES:
            row = dino_per_k[str(k)]
            lines.append(
                f"| {k} | {row['knn_mean_year_gap']:.2f} | "
                f"{row['random_mean_year_gap']:.2f} | {row['random_std_year_gap']:.3f} | "
                f"{row['pct_reduction']:.1f} | {row['z_score']:.2f} | "
                f"{row['empirical_p_value']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `embeddings/picasso_clip_vitb32.npy` + `embeddings/picasso_clip_vitb32_index.csv`",
            "- `results/e5_metrics.json`",
            "- `results/e5_yeargap_distributions.csv` (k=10 per-painting gaps)",
        ]
    )
    if dino_per_k is not None:
        lines.append(
            "- `embeddings/picasso_dinov2_base.npy` + "
            "`embeddings/picasso_dinov2_base_index.csv`"
        )

    summary_path = RESULTS_DIR / "e5_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="E5 Picasso chronology metric")
    parser.add_argument(
        "--skip-dinov2",
        action="store_true",
        help="Skip optional DINOv2 ViT-B/14 embedding and metrics",
    )
    args = parser.parse_args()

    set_seeds()
    device = pick_device()
    print(f"Device: {device}")

    corpus = load_corpus()
    years = corpus["year"].to_numpy(dtype=np.int32)
    abs_paths = [REPO_ROOT / p for p in corpus["path"]]

    year_min = int(years.min())
    year_max = int(years.max())
    print(f"Corpus: {len(corpus)} paintings, years {year_min}–{year_max}")

    clip_emb_path = EMBEDDINGS_DIR / "picasso_clip_vitb32.npy"
    clip_index_path = EMBEDDINGS_DIR / "picasso_clip_vitb32_index.csv"

    print("Embedding with CLIP ViT-B/32 …")
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    clip_model.eval()
    clip_embeddings = embed_clip(abs_paths, clip_model, clip_processor, device)
    save_embeddings(clip_embeddings, corpus, clip_emb_path, clip_index_path)
    print(f"Saved {clip_emb_path} shape {clip_embeddings.shape}")

    del clip_model
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()

    print("Computing chronology metrics (CLIP) …")
    clip_per_k = evaluate_backbone(clip_embeddings, years, seed_offset=0)
    dist_path = write_distributions_csv(clip_embeddings, years, corpus)
    print(f"Wrote {dist_path}")

    dino_per_k: dict[str, dict[str, float]] | None = None
    if not args.skip_dinov2:
        dino_emb_path = EMBEDDINGS_DIR / "picasso_dinov2_base.npy"
        dino_index_path = EMBEDDINGS_DIR / "picasso_dinov2_base_index.csv"
        print("Embedding with DINOv2 ViT-B/14 …")
        dino_embeddings = embed_dinov2(abs_paths, device)
        save_embeddings(dino_embeddings, corpus, dino_emb_path, dino_index_path)
        print(f"Saved {dino_emb_path} shape {dino_embeddings.shape}")
        print("Computing chronology metrics (DINOv2) …")
        dino_per_k = evaluate_backbone(dino_embeddings, years, seed_offset=500_000)

    metrics: dict[str, object] = {
        "description": (
            "Picasso chronology metric: mean absolute year gap to k nearest "
            "neighbours vs 1000-draw random baseline."
        ),
        "model": CLIP_MODEL_ID,
        "n_paintings": len(corpus),
        "year_range": [year_min, year_max],
        "k_values": K_VALUES,
        "n_random_draws": N_RANDOM_DRAWS,
        "random_seed": RANDOM_SEED,
        "distribution_k": K_DISTRIBUTION,
        "clip_vitb32": clip_per_k,
        "pilot_pct_reduction_range": list(PILOT_PCT_REDUCTION_RANGE),
    }
    if dino_per_k is not None:
        metrics["dinov2_vitb14"] = {
            "model": DINO_MODEL_ID,
            "per_k": dino_per_k,
        }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / "e5_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    summary_path = write_summary_md(metrics, clip_per_k, dino_per_k)

    print("=" * 60)
    print("E5 SUMMARY (CLIP ViT-B/32)")
    print("=" * 60)
    for k in K_VALUES:
        row = clip_per_k[str(k)]
        print(
            f"k={k:2d}: CLIP gap {row['knn_mean_year_gap']:.2f} yr | "
            f"random {row['random_mean_year_gap']:.2f} ± {row['random_std_year_gap']:.3f} | "
            f"reduction {row['pct_reduction']:.1f}% | p={row['empirical_p_value']:.4f}"
        )
    print()
    print(verdict_line(clip_per_k))
    print()
    print(f"Wrote {metrics_path}")
    print(f"Wrote {summary_path}")
    print()
    print("Library versions (reproducibility):")
    print(f"  torch: {torch.__version__}")
    print(f"  transformers: {transformers.__version__}")
    print(f"  scikit-learn: {sklearn.__version__}")
    print(f"  numpy: {np.__version__}")
    print(f"  pandas: {pd.__version__}")


if __name__ == "__main__":
    main()
