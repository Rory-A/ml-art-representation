# E5 — Picasso chronology metric (CLIP ViT-B/32)

1081-painting Picasso corpus with year annotations (1890–1973). Measures mean absolute creation-year gap between each painting and its k nearest CLIP neighbours (cosine distance), compared to a 1000-draw random-neighbour baseline.

**Caveat:** This metric conflates chronology with subject matter; we report the signal as real-but-entangled (see paper limitations).

- Corpus size: **1081** paintings
- Year range: **1890–1973**
- Model: `openai/clip-vit-base-patch32`

## Per-k results (CLIP ViT-B/32)

| k | CLIP gap | Random mean | Random std | % reduction | z-score | p-value |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 9.95 | 23.18 | 0.280 | 57.1 | -47.19 | 0.0000 |
| 5 | 10.73 | 23.18 | 0.225 | 53.7 | -55.36 | 0.0000 |
| 10 | 12.29 | 23.18 | 0.150 | 47.0 | -72.57 | 0.0000 |
| 20 | 13.81 | 23.18 | 0.105 | 40.4 | -89.21 | 0.0000 |

## Verdict

The pilot's 40–50% reduction **reproduces** (mean across k: 49.5%) and is **statistically significant** (empirical p < 0.05 for all k) against the 1000-draw random baseline.

## Secondary: DINOv2 ViT-B/14 (vision-only)

| k | DINO gap | Random mean | Random std | % reduction | z-score | p-value |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 9.82 | 23.18 | 0.270 | 57.6 | -49.46 | 0.0000 |
| 5 | 10.65 | 23.18 | 0.221 | 54.1 | -56.65 | 0.0000 |
| 10 | 11.91 | 23.17 | 0.157 | 48.6 | -71.63 | 0.0000 |
| 20 | 13.01 | 23.18 | 0.108 | 43.9 | -94.42 | 0.0000 |

## Artifacts

- `embeddings/picasso_clip_vitb32.npy` + `embeddings/picasso_clip_vitb32_index.csv`
- `results/e5_metrics.json`
- `results/e5_yeargap_distributions.csv` (k=10 per-painting gaps)
- `embeddings/picasso_dinov2_base.npy` + `embeddings/picasso_dinov2_base_index.csv`
