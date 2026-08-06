# E5 — Picasso chronology metric (CLIP ViT-B/32)

1081-painting Picasso corpus with year annotations (1890–1973). Measures mean absolute creation-year gap between each painting and its k nearest CLIP neighbours (cosine distance), compared to a 1000-draw random-neighbour baseline.

**Caveat:** This metric conflates chronology with subject matter; we report the signal as real-but-entangled (see paper limitations).

- Corpus size: **1081** paintings
- Year range: **1890–1973**
- Model: `openai/clip-vit-base-patch32`

## Per-k results (CLIP ViT-B/32)

| k | CLIP gap | Random mean | Random std | % reduction | z-score | p-value |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 9.89 | 23.18 | 0.280 | 57.3 | -47.39 | 0.0000 |
| 5 | 10.72 | 23.18 | 0.225 | 53.7 | -55.41 | 0.0000 |
| 10 | 12.30 | 23.18 | 0.150 | 46.9 | -72.54 | 0.0000 |
| 20 | 13.81 | 23.18 | 0.105 | 40.4 | -89.20 | 0.0000 |

## Verdict

The pilot's 40–50% reduction **reproduces** (mean across k: 49.6%) and is **statistically significant** (empirical p < 0.05 for all k) against the 1000-draw random baseline.

## Secondary: DINOv2 ViT-B/14 (vision-only)

| k | DINO gap | Random mean | Random std | % reduction | z-score | p-value |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 9.84 | 23.18 | 0.270 | 57.5 | -49.37 | 0.0000 |
| 5 | 10.66 | 23.18 | 0.221 | 54.0 | -56.61 | 0.0000 |
| 10 | 11.89 | 23.17 | 0.157 | 48.7 | -71.76 | 0.0000 |
| 20 | 13.02 | 23.18 | 0.108 | 43.9 | -94.41 | 0.0000 |

## Artifacts

- `embeddings/picasso_clip_vitb32.npy` + `embeddings/picasso_clip_vitb32_index.csv`
- `results/e5_metrics.json`
- `results/e5_yeargap_distributions.csv` (k=10 per-painting gaps)
- `embeddings/picasso_dinov2_base.npy` + `embeddings/picasso_dinov2_base_index.csv`
