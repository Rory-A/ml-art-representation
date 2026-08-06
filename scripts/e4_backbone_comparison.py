#!/usr/bin/env python3
"""
E4 — Backbone comparison: re-run E1–E3 across vision encoders.

Protocol unchanged from E1–E3; only the embedding backbone changes.
Compares pattern-level results (per-style profiles, recognisability vs style),
not raw absolute accuracies across encoders.
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torchvision
import transformers
from PIL import Image
from sklearn.neighbors import NearestNeighbors
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "data" / "paintings-by-style-v2" / "manifest.csv"
EMBEDDINGS_DIR = REPO_ROOT / "embeddings"
RESULTS_DIR = REPO_ROOT / "results"
BATCH_SIZE = 32
RANDOM_SEED = 42
K_HEADLINE = 5
TOL = 1e-4

# E1–E3 reference values (CLIP ViT-B/32)
REF_FULL_POOL = 0.8688
REF_LOAO = 0.7656
REF_ARTIST_RECOG = 0.4656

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

STYLE_SHORT: dict[str, str] = {
    "Abstract Expressionism": "AbEx",
    "Cubism": "Cubism",
    "Impressionism": "Impressionism",
    "Surrealism": "Surrealism",
}

N_WORKS_PER_ARTIST = 10
INCLUDE_RESNET = True


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    model_id: str
    description: str


BACKBONES: list[BackboneSpec] = [
    BackboneSpec(
        "clip_vitb32",
        "openai/clip-vit-base-patch32",
        "CLIP ViT-B/32 (reference)",
    ),
    BackboneSpec(
        "clip_vitl14",
        "openai/clip-vit-large-patch14",
        "CLIP ViT-L/14 (larger CLIP)",
    ),
    BackboneSpec(
        "dinov2_base",
        "facebook/dinov2-base",
        "DINOv2 ViT-B/14 (CLS token, vision-only)",
    ),
]

if INCLUDE_RESNET:
    BACKBONES.append(
        BackboneSpec(
            "resnet50_imagenet",
            "torchvision/resnet50_imagenet1k_v2",
            "ResNet-50 ImageNet (supervised baseline)",
        )
    )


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


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# --- E1/E2/E3 evaluation (verbatim protocol, Cubism label) ---


def predict_style_from_neighbors(neighbor_movements: np.ndarray) -> str:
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


def predict_artist_from_neighbors(neighbor_artists: np.ndarray) -> str:
    counts = Counter(neighbor_artists)
    max_count = max(counts.values())
    tied = [artist for artist, count in counts.items() if count == max_count]
    if len(tied) == 1:
        return tied[0]

    closest_artist = neighbor_artists[0]
    if closest_artist in tied:
        return closest_artist

    return sorted(tied)[0]


def knn_full_pool_style(
    embeddings: np.ndarray,
    movements: np.ndarray,
    k: int,
) -> tuple[np.ndarray, float, dict[str, float]]:
    n = len(embeddings)
    n_neighbors = min(k + 1, n)
    effective_k = max(1, min(k, n_neighbors - 1))

    nn_model = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    nn_model.fit(embeddings)
    _, indices = nn_model.kneighbors(embeddings)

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


def loao_style_classification(
    embeddings: np.ndarray,
    movements: np.ndarray,
    artists: np.ndarray,
    k: int,
) -> np.ndarray:
    n = len(embeddings)
    predictions = np.empty(n, dtype=object)
    unique_artists = np.unique(artists)

    for held_out_artist in unique_artists:
        query_mask = artists == held_out_artist
        query_indices = np.where(query_mask)[0]
        pool_indices = np.where(~query_mask)[0]

        pool_embeddings = embeddings[pool_indices]
        effective_k = min(k, len(pool_indices))

        nn_model = NearestNeighbors(n_neighbors=effective_k, metric="cosine")
        nn_model.fit(pool_embeddings)
        _, neighbor_positions = nn_model.kneighbors(embeddings[query_indices])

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


def knn_artist_classification(
    embeddings: np.ndarray,
    artists: np.ndarray,
    k: int,
) -> tuple[np.ndarray, float]:
    n = len(embeddings)
    n_neighbors = min(k + 1, n)
    effective_k = max(1, min(k, n_neighbors - 1))

    nn_model = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    nn_model.fit(embeddings)
    _, indices = nn_model.kneighbors(embeddings)

    predictions = np.empty(n, dtype=object)
    for i in range(n):
        neighbor_idx = indices[i, 1 : effective_k + 1]
        neighbor_artists = artists[neighbor_idx]
        predictions[i] = predict_artist_from_neighbors(neighbor_artists)

    overall = float((predictions == artists).mean())
    return predictions, overall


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


def per_style_loao_std(per_artist_df: pd.DataFrame) -> dict[str, float]:
    stats: dict[str, float] = {}
    for style in [movement_to_display(m) for m in MOVEMENT_ORDER]:
        subset = per_artist_df.loc[per_artist_df["movement"] == style, "loao_accuracy"]
        stats[style] = float(subset.std(ddof=0))
    return stats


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


def per_movement_recognisability(per_artist_df: pd.DataFrame) -> dict[str, float]:
    result: dict[str, float] = {}
    for movement in [movement_to_display(m) for m in MOVEMENT_ORDER]:
        subset = per_artist_df.loc[per_artist_df["movement"] == movement]
        result[movement] = float(subset["artist_recognisability"].mean())
    return result


# --- Embedding generation ---


def embed_clip(
    paths: list[Path],
    model_id: str,
    device: torch.device,
) -> np.ndarray:
    model = CLIPModel.from_pretrained(model_id).to(device)
    processor = CLIPProcessor.from_pretrained(model_id)
    model.eval()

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


def embed_dinov2(
    paths: list[Path],
    model_id: str,
    device: torch.device,
) -> np.ndarray:
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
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


def embed_resnet50(
    paths: list[Path],
    device: torch.device,
) -> np.ndarray:
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
    model = torchvision.models.resnet50(weights=weights).to(device)
    model.fc = nn.Identity()
    model.eval()
    preprocess = weights.transforms()

    embeddings: list[np.ndarray] = []
    for start in range(0, len(paths), BATCH_SIZE):
        batch_paths = paths[start : start + BATCH_SIZE]
        images = [Image.open(path).convert("RGB") for path in batch_paths]
        tensors = torch.stack([preprocess(img) for img in images]).to(device)

        with torch.no_grad():
            batch_emb = model(tensors)
            batch_emb = batch_emb / batch_emb.norm(dim=-1, keepdim=True)

        embeddings.append(batch_emb.cpu().numpy().astype(np.float32))

    return l2_normalize(np.vstack(embeddings))


def get_embed_fn(spec: BackboneSpec) -> Callable[[list[Path], torch.device], np.ndarray]:
    if spec.name == "resnet50_imagenet":
        return lambda paths, device: embed_resnet50(paths, device)
    if spec.name == "dinov2_base":
        return lambda paths, device: embed_dinov2(paths, spec.model_id, device)
    return lambda paths, device: embed_clip(paths, spec.model_id, device)


def save_embeddings(
    emb_matrix: np.ndarray,
    spec: BackboneSpec,
    manifest: pd.DataFrame,
) -> tuple[Path, Path]:
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    emb_path = EMBEDDINGS_DIR / f"{spec.name}.npy"
    index_path = EMBEDDINGS_DIR / f"{spec.name}_index.csv"

    np.save(emb_path, emb_matrix)
    index_df = pd.DataFrame(
        {
            "row": np.arange(len(manifest), dtype=int),
            "path": manifest["saved_path"],
            "artist": manifest["artist"],
            "movement": manifest["movement"],
        }
    )
    index_df.to_csv(index_path, index=False)
    return emb_path, index_path


@dataclass
class BackboneResults:
    spec: BackboneSpec
    emb_shape: tuple[int, int]
    full_pool_overall: float
    full_pool_per_style: dict[str, float]
    loao_overall: float
    loao_per_style: dict[str, float]
    loao_per_style_std: dict[str, float]
    artist_recog_overall: float
    artist_recog_per_movement: dict[str, float]
    per_artist_df: pd.DataFrame


def run_backbone_eval(
    spec: BackboneSpec,
    embeddings: np.ndarray,
    movements: np.ndarray,
    artists: np.ndarray,
) -> BackboneResults:
    _, full_pool_overall, full_pool_per_style = knn_full_pool_style(
        embeddings, movements, k=K_HEADLINE
    )

    loao_preds = loao_style_classification(
        embeddings, movements, artists, k=K_HEADLINE
    )
    loao_overall, loao_per_style = accuracy_from_predictions(loao_preds, movements)
    per_artist_loao = per_artist_loao_stats(loao_preds, movements, artists)
    loao_std = per_style_loao_std(per_artist_loao)

    artist_preds, artist_recog_overall = knn_artist_classification(
        embeddings, artists, k=K_HEADLINE
    )
    per_artist_recog = per_artist_recognisability_stats(
        artist_preds, artists, movements
    )
    artist_recog_per_movement = per_movement_recognisability(per_artist_recog)

    per_artist_df = per_artist_loao.merge(
        per_artist_recog[["artist", "artist_recognisability", "n_correct"]].rename(
            columns={"n_correct": "recog_n_correct"}
        ),
        on="artist",
        how="inner",
    )

    return BackboneResults(
        spec=spec,
        emb_shape=embeddings.shape,
        full_pool_overall=full_pool_overall,
        full_pool_per_style=full_pool_per_style,
        loao_overall=loao_overall,
        loao_per_style=loao_per_style,
        loao_per_style_std=loao_std,
        artist_recog_overall=artist_recog_overall,
        artist_recog_per_movement=artist_recog_per_movement,
        per_artist_df=per_artist_df,
    )


def check_reference(results: BackboneResults) -> bool:
    checks = [
        ("full_pool_style_acc", results.full_pool_overall, REF_FULL_POOL),
        ("loao_style_acc", results.loao_overall, REF_LOAO),
        ("artist_recog_acc", results.artist_recog_overall, REF_ARTIST_RECOG),
    ]
    all_pass = True
    print("  Consistency check vs E1–E3 reference (CLIP ViT-B/32):")
    for name, actual, expected in checks:
        ok = abs(actual - expected) < TOL
        status = "PASS" if ok else "FAIL"
        print(f"    {name}: {actual:.6f} (ref {expected:.4f}) → {status}")
        if not ok:
            all_pass = False
    return all_pass


def lowest_loao_style(loao_per_style: dict[str, float]) -> str:
    return min(loao_per_style, key=loao_per_style.get)


def cubism_positive_control(
    artist_recog_per_movement: dict[str, float],
    loao_per_style: dict[str, float],
) -> bool:
    """Cubism: lowest movement artist-recog + LOAO style above Surrealism (E3 control)."""
    cubism_recog = artist_recog_per_movement["Cubism"]
    lowest_recog = min(artist_recog_per_movement.values())
    return (
        cubism_recog == lowest_recog
        and loao_per_style["Cubism"] > loao_per_style["Surrealism"]
    )


def write_outputs(all_results: list[BackboneResults]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Master table
    master_rows: list[dict[str, object]] = []
    for r in all_results:
        row: dict[str, object] = {
            "backbone": r.spec.name,
            "model_id": r.spec.model_id,
            "embedding_dim": r.emb_shape[1],
            "full_pool_style_acc": r.full_pool_overall,
            "loao_style_acc": r.loao_overall,
            "artist_recog_acc": r.artist_recog_overall,
        }
        for style in [movement_to_display(m) for m in MOVEMENT_ORDER]:
            short = STYLE_SHORT[style]
            row[f"loao_{short}"] = r.loao_per_style[style]
            row[f"loao_{short}_std"] = r.loao_per_style_std[style]
        master_rows.append(row)

    master_df = pd.DataFrame(master_rows)
    master_path = RESULTS_DIR / "e4_master_table.csv"
    master_df.to_csv(master_path, index=False)

    # LOAO per-style (long format)
    loao_rows: list[dict[str, object]] = []
    for r in all_results:
        for style in [movement_to_display(m) for m in MOVEMENT_ORDER]:
            loao_rows.append(
                {
                    "backbone": r.spec.name,
                    "style": style,
                    "loao_accuracy": r.loao_per_style[style],
                    "loao_std_across_artists": r.loao_per_style_std[style],
                }
            )
    loao_df = pd.DataFrame(loao_rows)
    loao_path = RESULTS_DIR / "e4_loao_per_style.csv"
    loao_df.to_csv(loao_path, index=False)

    # Positive control
    pc_rows: list[dict[str, object]] = []
    for r in all_results:
        for movement in [movement_to_display(m) for m in MOVEMENT_ORDER]:
            pc_rows.append(
                {
                    "backbone": r.spec.name,
                    "movement": movement,
                    "mean_artist_recognisability": r.artist_recog_per_movement[movement],
                    "loao_style_accuracy": r.loao_per_style[movement],
                }
            )
    pc_df = pd.DataFrame(pc_rows)
    pc_path = RESULTS_DIR / "e4_positive_control.csv"
    pc_df.to_csv(pc_path, index=False)

    # Per-artist per backbone
    for r in all_results:
        artist_path = RESULTS_DIR / f"e4_per_artist_{r.spec.name}.csv"
        r.per_artist_df.to_csv(artist_path, index=False)

    # Summary markdown
    write_summary(all_results, master_df, loao_df, pc_df)


def write_summary(
    all_results: list[BackboneResults],
    master_df: pd.DataFrame,
    loao_df: pd.DataFrame,
    pc_df: pd.DataFrame,
) -> None:
    lines = [
        "# E4 — Backbone comparison (E1–E3 across encoders)",
        "",
        "Protocol identical to E1–E3; only the image encoder changes. "
        "All images opened as RGB with each model's standard preprocessing. "
        "Embeddings are L2-normalised; classification uses cosine distance, k=5.",
        "",
        "## Fairness / interpretation",
        "",
        "Absolute accuracies are **not** directly comparable across encoders "
        "(different dimensionalities, different pretraining objectives). "
        "All cross-backbone comparisons are **pattern-level**: the shape of "
        "the per-style LOAO profile and the direction of the "
        "recognisability-vs-style relationship, not raw point gaps.",
        "",
        "## Library versions",
        "",
        f"- torch: {torch.__version__}",
        f"- transformers: {transformers.__version__}",
        f"- torchvision: {torchvision.__version__}",
        f"- scikit-learn: {sklearn.__version__}",
        f"- numpy: {np.__version__}",
        f"- pandas: {pd.__version__}",
        "",
        "## Master table",
        "",
    ]

    # Master table as markdown
    cols = [
        "backbone",
        "full_pool_style_acc",
        "loao_style_acc",
        "artist_recog_acc",
        "loao_AbEx",
        "loao_Cubism",
        "loao_Impressionism",
        "loao_Surrealism",
    ]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines.extend([header, sep])
    for _, row in master_df.iterrows():
        vals = [str(row[c]) if c == "backbone" else f"{row[c]:.4f}" for c in cols]
        lines.append("| " + " | ".join(vals) + " |")

    lines.extend(["", "## Per-style LOAO accuracy (backbone × style)", ""])
    pivot_styles = [movement_to_display(m) for m in MOVEMENT_ORDER]
    header2 = "| backbone | " + " | ".join(pivot_styles) + " |"
    sep2 = "| " + " | ".join(["---"] * (len(pivot_styles) + 1)) + " |"
    lines.extend([header2, sep2])
    for r in all_results:
        vals = [f"{r.loao_per_style[s]:.4f}" for s in pivot_styles]
        lines.append(f"| {r.spec.name} | " + " | ".join(vals) + " |")

    lines.extend(["", "## Positive control (artist-recog vs LOAO style)", ""])
    header3 = "| backbone | movement | artist_recog | loao_style |"
    sep3 = "| --- | --- | ---:| ---:|"
    lines.extend([header3, sep3])
    for _, row in pc_df.iterrows():
        lines.append(
            f"| {row['backbone']} | {row['movement']} | "
            f"{row['mean_artist_recognisability']:.4f} | "
            f"{row['loao_style_accuracy']:.4f} |"
        )

    lines.extend(["", "## Per-backbone notes", ""])
    for r in all_results:
        lowest = lowest_loao_style(r.loao_per_style)
        cubism_pc = cubism_positive_control(
            r.artist_recog_per_movement, r.loao_per_style
        )
        lines.append(f"### {r.spec.name} ({r.spec.description})")
        lines.append(f"- Embedding shape: {r.emb_shape}")
        lines.append(
            f"- Full-pool style: {r.full_pool_overall:.4f}; "
            f"LOAO style: {r.loao_overall:.4f}; "
            f"Artist recog: {r.artist_recog_overall:.4f}"
        )
        lines.append(f"- Lowest LOAO style: **{lowest}** ({r.loao_per_style[lowest]:.4f})")
        lines.append(
            f"- Cubism positive control (lowest recog + high LOAO): "
            f"**{'yes' if cubism_pc else 'no'}** "
            f"(Cubism recog={r.artist_recog_per_movement['Cubism']:.4f}, "
            f"LOAO={r.loao_per_style['Cubism']:.4f})"
        )
        lines.append("")

    # Verdicts
    surrealism_lowest_all = all(
        lowest_loao_style(r.loao_per_style) == "Surrealism" for r in all_results
    )
    cubism_pc_count = sum(
        1
        for r in all_results
        if cubism_positive_control(r.artist_recog_per_movement, r.loao_per_style)
    )
    cubism_pc_failures = [
        r.spec.name
        for r in all_results
        if not cubism_positive_control(r.artist_recog_per_movement, r.loao_per_style)
    ]

    clip_ref = next(r for r in all_results if r.spec.name == "clip_vitb32")
    dino = next((r for r in all_results if r.spec.name == "dinov2_base"), None)
    clip_cubism_pc = cubism_positive_control(
        clip_ref.artist_recog_per_movement, clip_ref.loao_per_style
    )
    dino_cubism_pc = (
        cubism_positive_control(dino.artist_recog_per_movement, dino.loao_per_style)
        if dino is not None
        else False
    )
    surrealism_both = (
        dino is not None
        and lowest_loao_style(clip_ref.loao_per_style) == "Surrealism"
        and lowest_loao_style(dino.loao_per_style) == "Surrealism"
    )

    if cubism_pc_count == len(all_results):
        cubism_verdict = "Yes"
    elif cubism_pc_count == 0:
        cubism_verdict = "No"
    else:
        cubism_verdict = (
            f"Mostly — replicates for {cubism_pc_count}/{len(all_results)} backbones; "
            f"fails for {', '.join(cubism_pc_failures)}"
        )

    if dino is None:
        dino_verdict = "N/A (DINOv2 not run)"
    elif surrealism_both and clip_cubism_pc and dino_cubism_pc:
        dino_verdict = "Yes"
    elif surrealism_both:
        dino_verdict = (
            "Partially — both rank Surrealism as most fragile under LOAO, but DINOv2 "
            "breaks the Cubism positive control"
        )
    else:
        dino_verdict = "No"

    lines.extend(
        [
            "## Verdicts",
            "",
            f"1. **Does Surrealism remain the most fragile style under LOAO for every "
            f"backbone?** {'Yes' if surrealism_lowest_all else 'No'} — "
            f"lowest LOAO style: "
            + ", ".join(
                f"{r.spec.name}={lowest_loao_style(r.loao_per_style)}"
                for r in all_results
            ),
            "",
            f"2. **Does the Cubism positive control (low artist-recog, high style-robustness) "
            f"replicate?** {cubism_verdict}.",
            "",
            f"3. **Does DINOv2 (no text training) show the same pattern as CLIP?** "
            f"{dino_verdict}.",
            "",
            "## Artifacts",
            "",
            "- `results/e4_master_table.csv`",
            "- `results/e4_loao_per_style.csv`",
            "- `results/e4_positive_control.csv`",
            "- `results/e4_per_artist_<backbone>.csv`",
            "- `embeddings/<backbone>.npy` + `embeddings/<backbone>_index.csv`",
        ]
    )

    summary_path = RESULTS_DIR / "e4_summary.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")


def main() -> None:
    set_seeds()
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)
    if len(manifest) != 320:
        raise ValueError(f"Expected 320 images, found {len(manifest)}")

    paths = [REPO_ROOT / p for p in manifest["saved_path"]]
    movements = manifest["movement"].astype(str).to_numpy()
    artists = manifest["artist"].astype(str).to_numpy()

    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} image(s), e.g. {missing[0]}")

    device = get_device()
    print("E4 — Backbone comparison (E1–E3 across encoders)")
    print(f"Device: {device}")
    print(f"Backbones: {[b.name for b in BACKBONES]}")
    print()

    all_results: list[BackboneResults] = []

    for i, spec in enumerate(BACKBONES):
        print(f"[{i + 1}/{len(BACKBONES)}] {spec.name} — {spec.description}")
        print(f"  Model: {spec.model_id}")

        embed_fn = get_embed_fn(spec)
        print("  Computing embeddings ...")
        emb_matrix = embed_fn(paths, device)
        if emb_matrix.shape[0] != 320:
            raise ValueError(f"Expected 320 rows, got {emb_matrix.shape[0]}")

        emb_path, index_path = save_embeddings(emb_matrix, spec, manifest)
        print(f"  Saved {emb_path} (shape {emb_matrix.shape})")
        print(f"  Saved {index_path}")

        print("  Running E1–E3 evaluations ...")
        results = run_backbone_eval(spec, emb_matrix, movements, artists)
        all_results.append(results)

        print(
            f"  Full-pool={results.full_pool_overall:.4f}, "
            f"LOAO={results.loao_overall:.4f}, "
            f"Artist-recog={results.artist_recog_overall:.4f}"
        )

        if spec.name == "clip_vitb32":
            if not check_reference(results):
                print()
                print("STOP: ViT-B/32 consistency check FAILED. Not running further backbones.")
                sys.exit(1)
            print("  Reference reproduction: PASS — proceeding with remaining backbones.")
        print()

    print("Writing E4 outputs ...")
    write_outputs(all_results)

    print()
    print("=" * 60)
    print("E4 COMPLETE")
    print("=" * 60)
    for r in all_results:
        lowest = lowest_loao_style(r.loao_per_style)
        print(
            f"  {r.spec.name}: full={r.full_pool_overall:.4f}, "
            f"LOAO={r.loao_overall:.4f}, recog={r.artist_recog_overall:.4f}, "
            f"lowest LOAO style={lowest}"
        )
    print()
    print("Library versions:")
    print(f"  torch: {torch.__version__}")
    print(f"  transformers: {transformers.__version__}")
    print(f"  torchvision: {torchvision.__version__}")
    print(f"  scikit-learn: {sklearn.__version__}")


if __name__ == "__main__":
    main()
