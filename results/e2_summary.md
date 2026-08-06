# E2 — Leave-one-artist-out style classification (CLIP ViT-B/32)

Each of 320 works is classified exactly once, when its own artist is held out of the neighbour pool. Compares against E1 full-pool accuracy to measure silent artist-identity contribution.

## Step 0 — Naming fix verdict

- E1 display label: **Analytical Cubism**
- E2 display label: **Cubism**
- Ground-truth key: `cubism`
- Verdict: **cosmetic** — Classification and joins use movement slug 'cubism' in manifest and embeddings index. 'Analytical Cubism' in E1 was only MOVEMENT_TO_DISPLAY for reports/plots. E2 outputs use 'Cubism'. No load-bearing keys changed.

## Protocol note

When an artist is held out, their movement has **70** reference works; the other three movements each have **80**. This mild imbalance is inherent to LOAO and was not rebalanced.

## Full-pool consistency check

- Recomputed full-pool k=5 overall: **0.8688**
- E1 reference: **0.8688**
- Match: **yes**

## LOAO results (k=5, headline)

- Overall LOAO accuracy: **0.7656**

### Per-style LOAO accuracy

- Abstract Expressionism: 0.8500
- Cubism: 0.8000
- Impressionism: 0.9000
- Surrealism: 0.5125

## LOAO results (k=3)

- Overall LOAO accuracy: **0.7812**

- Abstract Expressionism: 0.8875
- Cubism: 0.8250
- Impressionism: 0.9125
- Surrealism: 0.5000

## Full-pool vs LOAO comparison (k=5)

| Style | Full-pool | LOAO | Drop | LOAO mean (artists) | LOAO std (artists) |
|---|---:|---:|---:|---:|---:|
| Abstract Expressionism | 0.9750 | 0.8500 | 0.1250 | 0.8500 | 0.2500 |
| Cubism | 0.8500 | 0.8000 | 0.0500 | 0.8000 | 0.1871 |
| Impressionism | 0.9375 | 0.9000 | 0.0375 | 0.9000 | 0.1323 |
| Surrealism | 0.7125 | 0.5125 | 0.2000 | 0.5125 | 0.2260 |
| Overall | 0.8688 | 0.7656 | 0.1031 | 0.7656 | 0.2532 |

## Per-style LOAO variance across held-out artists (k=5)

Std across the 8 held-out artists replaces the pilot's random-seed std. High std indicates a style held together by artist identity rather than shared form.

- Abstract Expressionism: mean=0.8500, std=0.2500
- Cubism: mean=0.8000, std=0.1871
- Impressionism: mean=0.9000, std=0.1323
- Surrealism: mean=0.5125, std=0.2260

## Surrealism artists (sorted by LOAO accuracy)

- Leonora Carrington: 0.8000 (8/10)
- Yves Tanguy: 0.7000 (7/10)
- Paul Delvaux: 0.6000 (6/10)
- Rene Magritte: 0.6000 (6/10)
- Salvador Dali: 0.6000 (6/10)
- Max Ernst: 0.5000 (5/10)
- Andre Masson: 0.2000 (2/10)
- Joan Miro: 0.1000 (1/10)

## LOAO confusion matrix (k=5)

Saved to `results/e2_confusion_matrix.csv`.

## Artifacts

- Metrics: `results/e2_metrics.json`
- Per-artist: `results/e2_per_artist.csv`
- Per-style: `results/e2_per_style.csv`
- Confusion matrix: `results/e2_confusion_matrix.csv`
