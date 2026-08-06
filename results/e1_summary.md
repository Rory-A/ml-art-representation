# E1 — Style separability (CLIP ViT-B/32, frozen 320-image dataset)

**Note:** These are descriptive full-pool clustering metrics on the frozen dataset. They measure how styles separate when every painting may act as a neighbour; they are **not** a generalisation estimate.

## 5-NN style classification (cosine distance, k=5)

- Overall accuracy: **0.8688**
- Chance baseline: 25% (4 balanced classes × 80 images)
- Majority-class baseline: 25%

### Per-style accuracy

- Abstract Expressionism: 0.9750
- Analytical Cubism: 0.8500
- Impressionism: 0.9375
- Surrealism: 0.7125

## k robustness sweep

| k | accuracy |
|---:|---:|
| 1 | 0.8656 |
| 3 | 0.8875 |
| 5 | 0.8688 (headline) |
| 7 | 0.8688 |
| 9 | 0.8688 |

## Silhouette scores

- Overall mean: **0.0660**
- Metric: Euclidean on L2-normalised 512-d embeddings (same neighbour ordering as cosine).

### Per-style mean silhouette

- Abstract Expressionism: 0.1149
- Analytical Cubism: 0.1033
- Impressionism: 0.0847
- Surrealism: -0.0389

## Pilot comparison (5-NN overall and per-style)

- Overall: pilot 0.957 → this run 0.8688 (down)

- Abstract Expressionism: pilot 0.971 → this run 0.9750 (up)
- Analytical Cubism: pilot 1.000 → this run 0.8500 (down)
- Impressionism: pilot 0.971 → this run 0.9375 (down)
- Surrealism: pilot 0.886 → this run 0.7125 (down)

## Artifacts

- Embeddings: `embeddings/clip_vitb32.npy`
- Index: `embeddings/clip_vitb32_index.csv`
- Metrics: `results/e1_metrics.json`
- Confusion matrix: `results/e1_confusion_matrix.csv`
- UMAP coords: `results/e1_umap_coords.csv`
- UMAP figure: `results/e1_umap.png`
