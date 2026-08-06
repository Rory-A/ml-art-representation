# E3 — Artist-recognisability control (CLIP ViT-B/32)

Full-pool leave-one-out 5-NN artist classification on frozen embeddings. Cross-tabbed against E2 leave-one-artist-out style accuracy to test whether style-collapse artists were carried by artist memorisation.

## Overall artist-classification accuracy

- **0.4656** across 320 works (32 artists × 10 works)
- Chance baseline (1/32): **0.03125**
- Majority-class baseline (balanced 32×10): **0.03125**

## Per-movement mean artist-recognisability

| Movement | Mean recognisability | Artists |
|---|---:|---:|
| Abstract Expressionism | 0.7125 | 8 |
| Cubism | 0.2375 | 8 |
| Impressionism | 0.4000 | 8 |
| Surrealism | 0.5125 | 8 |

## E3 vs E2 correlation (32 artists)

- Pearson *r*: **0.0629**
- Spearman ρ: **0.1516**

A negative correlation indicates that more self-recognisable artists generalise style less well when held out — the artist-memorisation signature.

## High-recognisability / low-style quadrant

Thresholds: recognisability ≥ 0.4500 (median), style LOAO < 0.9000 (median).

- **Arshile Gorky** (Abstract Expressionism): recognisability=0.9000, style LOAO=0.2000
- **Joan Miro** (Surrealism): recognisability=0.5000, style LOAO=0.1000
- **Leonora Carrington** (Surrealism): recognisability=0.6000, style LOAO=0.8000
- **Max Ernst** (Surrealism): recognisability=0.5000, style LOAO=0.5000
- **Paul Delvaux** (Surrealism): recognisability=1.0000, style LOAO=0.6000
- **Yves Tanguy** (Surrealism): recognisability=0.8000, style LOAO=0.7000

## Named E2 memorisation cases

| Artist | Movement | Recognisability (E3) | Style LOAO (E2) |
|---|---|---:|---:|
| Andre Masson | Surrealism | 0.3000 | 0.2000 |
| Arshile Gorky | Abstract Expressionism | 0.9000 | 0.2000 |
| Joan Miro | Surrealism | 0.5000 | 0.1000 |

## Artifacts

- Metrics: `results/e3_metrics.json`
- Per-artist recognisability: `results/e3_per_artist_recognisability.csv`
- E3–E2 join: `results/e3_join_e2.csv`
- Per-movement: `results/e3_per_movement.csv`
