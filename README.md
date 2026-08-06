# Style or Signature?

Code, data and results for **"Style or Signature? Artist-Disjoint Evaluation of
Style Classification in Frozen Vision Embeddings"**, VISART VIII at ECCV 2026.

Frozen vision embeddings such as CLIP separate art-historical movements well
when accuracy is measured over a single pool of works. This repository contains
the experiments showing that a substantial part of that accuracy is artist
recognition rather than style recognition, and that the size of the effect
varies sharply by movement.

Headline numbers, CLIP ViT-B/32 over 320 paintings.

| | Full pool | Artist-disjoint |
|---|---|---|
| Overall 5-NN style accuracy | 0.869 | 0.766 |
| Surrealism | 0.713 | 0.513 |
| Impressionism | 0.938 | 0.900 |

The pattern holds across CLIP ViT-L/14, the self-supervised DINOv2 ViT-B/14 and
a supervised ImageNet ResNet-50, so it is not an artefact of language
supervision.

## Dataset

`data/paintings-by-style-v2` holds 320 paintings, four movements by eight
artists by ten works, drawn from the `Artificio/WikiArt` release on Hugging
Face.

`manifest.csv` records the provenance of every image and `checksums.txt` holds
a SHA-256 for each, so the set is verifiable and cannot drift.
`dataset_selection_spec.md` documents the selection criterion, the rosters, the
four margin decisions, and the approaches that were tested and rejected.

The images are 256 by 256 thumbnails as distributed by that release. They are
included so the experiments can be run directly. Copyright in the underlying
works rests with the artists and their estates, and nothing here licenses
reuse of the images themselves.

## Running the experiments

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run in order. Each stage reads what the previous one wrote.

| Step | Script | Produces |
|---|---|---|
| E1 | `scripts/e1_style_separability.py` | Full-pool 5-NN separability, CLIP ViT-B/32. Embeds the 320 images and caches them. |
| E2 | `scripts/e2_loao_style_classification.py` | Leave-one-artist-out 5-NN style classification. |
| E3 | `scripts/e3_artist_recognisability.py` | Artist recognisability, joined against E2. |
| E4 | `scripts/e4_backbone_comparison.py` | The same pipeline across all four encoders. |
| Figures | `scripts/generate_publication_figures.py` | Reads `results/`, writes `figures/`. |

On Apple Silicon with MPS the whole sequence takes under a minute. Only the
first run is slow, because E4 downloads four pretrained models before it can
embed the dataset.

`scripts/build_dataset.py` rebuilds the dataset from Hugging Face. It is not
needed to reproduce the results, since the dataset is committed, and it
downloads several gigabytes on first run.

`scripts/detect_near_duplicates.py` runs the near-duplicate screen reported in
the paper.

## Where the paper's numbers come from

| Paper | File |
|---|---|
| Section 5.1, full-pool accuracies | `results/e1_metrics.json`, `results/e1_confusion_matrix.csv` |
| Table 1, artist-disjoint results | `results/e2_per_style.csv`, `results/e2_metrics.json` |
| Figure 1, per-artist view | `figures/fig_per_artist.pdf` from `results/e2_per_artist.csv` |
| Table 2, recognisability against robustness | `results/e3_per_movement.csv`, `results/e2_per_style.csv` |
| Table 3, encoder comparison | `results/e4_master_table.csv` |

`results/` is committed, so the published numbers can be checked without
running anything.

## Reproducibility notes

The classification results are deterministic. Rerunning E1 to E4 on a clean
environment with a newer library stack than the original run reproduces every
accuracy figure in the paper exactly, and reproduces the E4 encoder table
byte for byte. Embeddings differ at the bit level across stacks but agree to
within 1e-6, which does not move any nearest-neighbour result.

Two things do not reproduce bit for bit. UMAP coordinates drift across
`umap-learn` and `numba` versions despite a fixed `random_state`, so
`e1_umap_coords.csv` and any plot from it should be treated as illustrative.
No UMAP output appears in the paper. Embeddings are not committed, since they
are large and regenerated automatically when missing.

## Not part of the paper

`scripts/exploratory/` holds the live WikiArt scraping and full-resolution
fetch experiments that were tested and rejected. See
`dataset_selection_spec.md` for why.

`notebooks/` and `reports/` hold the earlier pilot study on a smaller,
unbalanced 140-image set with a random artist holdout rather than a strict
leave-one-artist-out protocol. It is superseded by the scripts above and kept
for provenance. Its numbers are not the paper's numbers.

## Citation

See `CITATION.cff`.

## Licence

Code and documentation are MIT licensed, see `LICENSE`. This does not extend to
the painting reproductions under `data/`, which are third-party works included
for research reproduction only.
