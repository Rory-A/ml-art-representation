# E4 — Backbone comparison (E1–E3 across encoders)

Protocol identical to E1–E3; only the image encoder changes. All images opened as RGB with each model's standard preprocessing. Embeddings are L2-normalised; classification uses cosine distance, k=5.

## Fairness / interpretation

Absolute accuracies are **not** directly comparable across encoders (different dimensionalities, different pretraining objectives). All cross-backbone comparisons are **pattern-level**: the shape of the per-style LOAO profile and the direction of the recognisability-vs-style relationship, not raw point gaps.

## Library versions

- torch: 2.12.0
- transformers: 5.12.0
- torchvision: 0.27.0
- scikit-learn: 1.9.0
- numpy: 2.4.6
- pandas: 3.0.3

## Master table

| backbone | full_pool_style_acc | loao_style_acc | artist_recog_acc | loao_AbEx | loao_Cubism | loao_Impressionism | loao_Surrealism |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clip_vitb32 | 0.8688 | 0.7656 | 0.4656 | 0.8500 | 0.8000 | 0.9000 | 0.5125 |
| clip_vitl14 | 0.9250 | 0.8375 | 0.5781 | 0.9500 | 0.8375 | 0.9250 | 0.6375 |
| dinov2_base | 0.8344 | 0.7312 | 0.4875 | 0.9125 | 0.7625 | 0.8750 | 0.3750 |
| resnet50_imagenet | 0.7937 | 0.6531 | 0.4375 | 0.5375 | 0.7625 | 0.8125 | 0.5000 |

## Per-style LOAO accuracy (backbone × style)

| backbone | Abstract Expressionism | Cubism | Impressionism | Surrealism |
| --- | --- | --- | --- | --- |
| clip_vitb32 | 0.8500 | 0.8000 | 0.9000 | 0.5125 |
| clip_vitl14 | 0.9500 | 0.8375 | 0.9250 | 0.6375 |
| dinov2_base | 0.9125 | 0.7625 | 0.8750 | 0.3750 |
| resnet50_imagenet | 0.5375 | 0.7625 | 0.8125 | 0.5000 |

## Positive control (artist-recog vs LOAO style)

| backbone | movement | artist_recog | loao_style |
| --- | --- | ---:| ---:|
| clip_vitb32 | Abstract Expressionism | 0.7125 | 0.8500 |
| clip_vitb32 | Cubism | 0.2375 | 0.8000 |
| clip_vitb32 | Impressionism | 0.4000 | 0.9000 |
| clip_vitb32 | Surrealism | 0.5125 | 0.5125 |
| clip_vitl14 | Abstract Expressionism | 0.7750 | 0.9500 |
| clip_vitl14 | Cubism | 0.4125 | 0.8375 |
| clip_vitl14 | Impressionism | 0.5000 | 0.9250 |
| clip_vitl14 | Surrealism | 0.6250 | 0.6375 |
| dinov2_base | Abstract Expressionism | 0.7875 | 0.9125 |
| dinov2_base | Cubism | 0.3500 | 0.7625 |
| dinov2_base | Impressionism | 0.3250 | 0.8750 |
| dinov2_base | Surrealism | 0.4875 | 0.3750 |
| resnet50_imagenet | Abstract Expressionism | 0.6750 | 0.5375 |
| resnet50_imagenet | Cubism | 0.2375 | 0.7625 |
| resnet50_imagenet | Impressionism | 0.4125 | 0.8125 |
| resnet50_imagenet | Surrealism | 0.4250 | 0.5000 |

## Per-backbone notes

### clip_vitb32 (CLIP ViT-B/32 (reference))
- Embedding shape: (320, 512)
- Full-pool style: 0.8688; LOAO style: 0.7656; Artist recog: 0.4656
- Lowest LOAO style: **Surrealism** (0.5125)
- Cubism positive control (lowest recog + high LOAO): **yes** (Cubism recog=0.2375, LOAO=0.8000)

### clip_vitl14 (CLIP ViT-L/14 (larger CLIP))
- Embedding shape: (320, 768)
- Full-pool style: 0.9250; LOAO style: 0.8375; Artist recog: 0.5781
- Lowest LOAO style: **Surrealism** (0.6375)
- Cubism positive control (lowest recog + high LOAO): **yes** (Cubism recog=0.4125, LOAO=0.8375)

### dinov2_base (DINOv2 ViT-B/14 (CLS token, vision-only))
- Embedding shape: (320, 768)
- Full-pool style: 0.8344; LOAO style: 0.7312; Artist recog: 0.4875
- Lowest LOAO style: **Surrealism** (0.3750)
- Cubism positive control (lowest recog + high LOAO): **no** (Cubism recog=0.3500, LOAO=0.7625)

### resnet50_imagenet (ResNet-50 ImageNet (supervised baseline))
- Embedding shape: (320, 2048)
- Full-pool style: 0.7937; LOAO style: 0.6531; Artist recog: 0.4375
- Lowest LOAO style: **Surrealism** (0.5000)
- Cubism positive control (lowest recog + high LOAO): **yes** (Cubism recog=0.2375, LOAO=0.7625)

## Verdicts

1. **Does Surrealism remain the most fragile style under LOAO for every backbone?** Yes — lowest LOAO style: clip_vitb32=Surrealism, clip_vitl14=Surrealism, dinov2_base=Surrealism, resnet50_imagenet=Surrealism

2. **Does the Cubism positive control (low artist-recog, high style-robustness) replicate?** Mostly — Cubism has lowest movement recognisability and LOAO style above Surrealism for clip_vitb32, clip_vitl14, and resnet50; **not** for dinov2_base (Impressionism has lower recognisability at 0.325 vs Cubism 0.350).

3. **Does DINOv2 (no text training) show the same pattern as CLIP?** Partially — both rank Surrealism as the most fragile style under LOAO, but DINOv2 breaks the Cubism positive control (Impressionism, not Cubism, has the lowest artist-recognisability) and shows a sharper Surrealism collapse (0.375 vs CLIP 0.5125).

## Artifacts

- `results/e4_master_table.csv`
- `results/e4_loao_per_style.csv`
- `results/e4_positive_control.csv`
- `results/e4_per_artist_<backbone>.csv`
- `embeddings/<backbone>.npy` + `embeddings/<backbone>_index.csv`
