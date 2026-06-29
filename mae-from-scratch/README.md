# Masked Autoencoder (MAE) — From Scratch in PyTorch

A complete from-scratch implementation of **Masked Autoencoders Are Scalable Vision Learners** (He et al., 2021) built entirely in PyTorch — no high-level wrappers, no pretrained weights.

> *"If we are not able to rebuild it, we don't understand it."*

---

## What is MAE?

A Masked Autoencoder is a self-supervised vision model that learns rich image representations by solving a simple pretext task:

1. Split an image into patches
2. Randomly mask **75%** of them
3. Train a Transformer encoder-decoder to reconstruct the missing patches from the visible **25%** only

The model never sees labels — it learns purely from the structure of images.

---

## Results

Trained on **Oxford Flowers102** (8,189 images at 224×224) for 200 epochs.

![Reconstruction 1](assets/reconstructions_flowers_01.png)
![Reconstruction 2](assets/reconstructions_flowers_02.jpg)
![Reconstruction 3](assets/reconstructions_flowers_03.png)

The model successfully reconstructs the global structure and color of masked flowers using only 25% of visible patches as context.

---

## Architecture

```
Image (224×224)
    │
    ▼
PatchEmbed          → splits into 196 patches of 16×16 via Conv2d
    │
    ▼
Random Masking      → keeps 25% visible (49/196 patches)
    │
    ▼
MAEEncoder          → 12-layer Transformer on visible patches only
    │               → learnable positional embeddings + CLS token
    ▼
MAEDecoder          → 4-layer Transformer reconstructing all 196 patches
    │               → mask tokens fill in missing positions
    ▼
Prediction Head     → linear projection to pixel space (16×16×3 = 768)
```

---

## Project Structure

```
mae-from-scratch/
├── README.md
├── assets/
│   └── reconstructions_flowers.png
├── checkpoints/
├── notebooks/
│   └── mae_from_scratch.ipynb
└── src/
    ├── __init__.py
    ├── components/
    │   ├── __init__.py
    │   ├── masking.py
    │   └── patch_embed.py
    ├── data/
    │   └── dataset.py
    ├── engine/
    │   ├── __init__.py
    │   ├── loss.py
    │   └── train.py
    ├── layers/
    │   ├── __init__.py
    │   ├── attention.py
    │   ├── block.py
    │   └── mlp.py
    ├── models/
    │   ├── __init__.py
    │   ├── decoder.py
    │   ├── encoder.py
    │   └── mae.py
    ├── positionembedding/
    │   ├── __init__.py
    │   └── learnable.py
    └── test/
        ├── __init__.py
        ├── 01_test_patch_embed.py
        ├── 02_test_pos_embd.py
        ├── 03_test_random_masking.py
        ├── 04_test_attention.py
        ├── 05_test_mlp.py
        ├── 06_test_block.py
        ├── 07_test_encoder.py
        ├── 08_test_decoder.py
        ├── 09_test_mae.py
        └── 10_test_losses.py
```

---

## Implementation Details

Every component is implemented from scratch:

| Component | Location |
|---|---|
| Patch Embedding | `src/components/patch_embed.py` |
| Random Masking | `src/components/masking.py` |
| Learnable Positional Embedding | `src/positionembedding/learnable.py` |
| Multi-Head Self-Attention | `src/layers/attention.py` |
| MLP Block | `src/layers/mlp.py` |
| Transformer Block | `src/layers/block.py` |
| MAE Encoder | `src/models/encoder.py` |
| MAE Decoder | `src/models/decoder.py` |
| Full MAE Model | `src/models/mae.py` |
| Loss Function | `src/engine/loss.py` |
| Training Loop | `src/engine/train.py` |
| Dataloader | `src/data/dataset.py` |

Each component includes unit tests covering output shapes, gradient flow, and optimizer updates.

---

## Training Configuration

| Hyperparameter | Value |
|---|---|
| Image size | 224×224 |
| Patch size | 16×16 |
| Mask ratio | 75% |
| Encoder depth | 12 layers |
| Encoder embed dim | 512 |
| Decoder depth | 4 layers |
| Decoder embed dim | 256 |
| Optimizer | AdamW |
| Learning rate | 1.5e-4 |
| Weight decay | 0.05 |
| Betas | (0.9, 0.95) |
| Scheduler | Cosine Annealing |
| Epochs | 200 |
| Batch size | 64 |

---

## How to Run

Open the notebook on Kaggle:

[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/zanteniwajdi/notebooka882fa1462)

Or run locally:

```bash
pip install torch torchvision matplotlib
jupyter notebook notebooks/mae_from_scratch.ipynb
```

---

## Limitations & Future Work

- **Small dataset** — Flowers102 has only 8,189 images. MAE was originally trained on ImageNet (1.2M images). Larger datasets would produce sharper reconstructions.
- **No fine-tuning** — this repo covers pretraining only. A natural next step is fine-tuning the encoder on a downstream classification task to evaluate learned representations.
- **Model size** — the encoder (512 dim, 12 layers) is smaller than the original ViT-Large used in the paper. Scaling up would improve quality.
- **No data augmentation** — only resize and ToTensor were used. Adding random crops and color jitter could improve generalization.

---

## References

- [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) — He et al., 2021

---

## Author

**Wajdi Zanteni** — Second-year engineering student at Sup'Com, Training Manager at MLS Machine Learning Sup'Com, member of RLS Research Labs Sup'Com.