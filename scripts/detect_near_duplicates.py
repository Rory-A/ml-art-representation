#!/usr/bin/env python3
"""
detect_near_duplicates.py

Embed all paintings in the style dataset with CLIP ViT-B/32 and flag likely
near-duplicate pairs (cosine similarity >= 0.95) for human review.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "data" / "paintings-by-style-v2" / "manifest.csv"
EMBEDDINGS_PATH = REPO_ROOT / "data" / "embeddings_clip_vitb32.npy"
INDEX_PATH = REPO_ROOT / "data" / "embeddings_clip_vitb32_index.csv"
FLAGGED_PATH = REPO_ROOT / "data" / "dup_check_flagged_pairs.csv"
MODEL_ID = "openai/clip-vit-base-patch32"
SIM_THRESHOLD = 0.95
BATCH_SIZE = 32


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return matrix / norms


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


def main() -> None:
    manifest = pd.read_csv(MANIFEST)
    paths = [REPO_ROOT / p for p in manifest["saved_path"]]
    artists = manifest["artist"].tolist()

    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} image(s), e.g. {missing[0]}")

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    model = CLIPModel.from_pretrained(MODEL_ID).to(device)
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model.eval()

    emb_matrix = embed_images(paths, model, processor, device)
    emb_matrix = l2_normalize(emb_matrix)

    np.save(EMBEDDINGS_PATH, emb_matrix)
    index_df = pd.DataFrame(
        {
            "row_index": np.arange(len(paths), dtype=int),
            "saved_path": manifest["saved_path"],
            "artist": manifest["artist"],
        }
    )
    index_df.to_csv(INDEX_PATH, index=False)

    # Cosine similarity equals dot product for L2-normalised embeddings.
    sim_matrix = emb_matrix @ emb_matrix.T

    flagged_rows: list[dict] = []
    n = len(paths)
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(sim_matrix[i, j])
            if sim < SIM_THRESHOLD:
                continue
            same_artist = artists[i] == artists[j]
            flagged_rows.append(
                {
                    "artist_a": artists[i],
                    "path_a": manifest["saved_path"].iloc[i],
                    "artist_b": artists[j],
                    "path_b": manifest["saved_path"].iloc[j],
                    "cosine_similarity": sim,
                    "same_artist": same_artist,
                }
            )

    columns = [
        "artist_a",
        "path_a",
        "artist_b",
        "path_b",
        "cosine_similarity",
        "same_artist",
    ]
    flagged_df = pd.DataFrame(flagged_rows, columns=columns)
    if not flagged_df.empty:
        flagged_df = flagged_df.sort_values(
            "cosine_similarity", ascending=False
        ).reset_index(drop=True)
    flagged_df.to_csv(FLAGGED_PATH, index=False)

    within_count = int(flagged_df["same_artist"].sum()) if not flagged_df.empty else 0
    cross_count = len(flagged_df) - within_count

    print(f"Images embedded: {len(paths)}")
    print(f"Flagged within-artist pairs (cosine >= {SIM_THRESHOLD}): {within_count}")
    print(f"Flagged cross-artist pairs (cosine >= {SIM_THRESHOLD}): {cross_count}")
    print(f"Embeddings saved to: {EMBEDDINGS_PATH}")
    print(f"Row index saved to: {INDEX_PATH}")
    print(f"Flagged pairs saved to: {FLAGGED_PATH}")


if __name__ == "__main__":
    main()
