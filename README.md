# Masked Autoencoder (MAE) — From Scratch in PyTorch

A from-scratch implementation of **Masked Autoencoders Are Scalable Vision Learners** (He et al., 2021),
packaged as `maevit`: an installable library with a reusable ViT encoder, YAML-driven experiments and an
SSL benchmark on STL-10.

> *"If we are not able to rebuild it, we don't understand it."*

---

# Overview

This repository reimplements the **Masked Autoencoder (MAE)** from first principles, to understand
self-supervised learning and Vision Transformers in depth, and then measures what the pre-training buys.

* **Models in pure PyTorch**: patch embedding, random masking, attention, transformer blocks, the
  asymmetric encoder/decoder and the loss are written by hand. `maevit.models` never imports Lightning.
* **Experiments in Lightning**: every run is `maevit fit -c <config>.yaml`. Logging, checkpoints,
  multi-GPU and the learning-rate schedule are shared across all methods.
* **The encoder is the product**: pre-training writes `encoder.pt`, which any project can load with
  `ViTEncoder.from_pretrained` and needs only `torch`.
* **A benchmark, not just a demo**: linear probe and fine-tuning, each against a randomly initialised
  baseline trained with the same recipe, plus a label-efficiency run on 10% of the labels.
* **muP**: an SP-vs-muP width sweep that checks whether the learning rate transfers across widths.

No pretrained weights and no external MAE or ViT libraries are used.

The design is explained, with UML diagrams, in [docs/architecture.md](docs/architecture.md).

---

# What is MAE?

A Masked Autoencoder is a self-supervised vision model that learns rich image representations by solving a simple pretext task:

1. Split an image into patches.
2. Randomly mask **75%** of them.
3. Encode only the remaining **25%** visible patches.
4. Reconstruct the missing patches.

The model never sees labels and learns purely from the structure of images.

---

# Why MAE?

Previous vision methods process every image patch, making training expensive.

MAE introduces a simple but powerful idea:

* Mask most of the image.
* Run the expensive Transformer encoder only on visible patches.

Since self-attention scales quadratically with sequence length (`O(N²)`), processing only 25% of the patches dramatically reduces computation and memory requirements.

This efficiency allows MAE to:

* train larger Vision Transformers,
* scale to larger datasets,
* learn strong representations from unlabeled images.

This is why the paper is called:

> **Masked Autoencoders Are Scalable Vision Learners**

---

# Architecture

Shown for the STL-10 setup (ViT-S/8 on 96×96 images).

```text
Image (96×96)
    │
    ▼
ViTEncoder.tokenize
    │
    ├── Split into 144 patches (8×8), linear projection to 384 dims
    └── Add fixed 2D sin-cos positional embeddings
    │
    ▼
RandomMasking
    │
    ├── Keep 25% of the tokens (36)
    └── Mask 75% of the tokens (108)
    │
    ▼
ViTEncoder.encode
    │
    ├── Prepend [CLS] token
    └── 12 transformer blocks on the visible tokens only
    │
    ▼
Latent (1 + 36 tokens)
    │
    ▼
MAEDecoder
    │
    ├── Project to 256 dims
    ├── Insert learnable mask tokens, restore order with ids_restore
    ├── Add decoder sin-cos positional embeddings
    └── 4 transformer blocks
    │
    ▼
Readout head → pixels of every patch (8·8·3 = 192 values)
```

---

# Random Masking and Sequence Restoration

During masking, patches are randomly shuffled and only the visible patches are passed to the encoder.

To reconstruct the image, the decoder:

1. Projects encoder latents.
2. Inserts learnable mask tokens.
3. Uses `ids_restore` to recover the original patch ordering.
4. Adds positional embeddings and reconstructs the complete image.

This asymmetric encoder-decoder design is one of the key innovations of MAE.

---

# Reconstruction Objective

The decoder predicts pixel values for **all patches**, but the loss is computed **only on the masked
patches**, against pixels normalised per patch (the paper's `norm_pix_loss`):

$$\mathcal{L} = \frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \|\tilde{x}_i - \hat{x}_i\|^2, \qquad \tilde{x}_i = \frac{x_i - \mu_i}{\sigma_i}$$

where $\mathcal{M}$ is the set of masked patches and $\mu_i, \sigma_i$ are the mean and standard deviation
of patch $i$. Restricting the loss to masked patches prevents a trivial identity mapping; normalising
each patch makes the model predict local structure rather than absolute brightness.

---

# The STL-10 benchmark

The question the benchmark answers: **how much does MAE pre-training help, compared with the same
network trained without it?** Every comparison changes one thing only, the initialisation.

| Run | Config | Encoder | What trains |
| --- | --- | --- | --- |
| MAE pre-training | `configs/stl10/pretrain.yaml` | random | encoder + decoder, on the 100k unlabeled images |
| Linear probe (MAE) | `configs/stl10/linear_probe.yaml` | `encoder.pt` | BatchNorm + linear head, encoder frozen |
| Linear probe (random) | `configs/stl10/linear_probe_random.yaml` | random | BatchNorm + linear head, encoder frozen |
| Fine-tune (MAE) | `configs/stl10/finetune.yaml` | `encoder.pt` | everything, layer-wise lr decay 0.75 |
| From scratch | `configs/stl10/scratch.yaml` | random | everything, same recipe, no layer decay |

Fine-tuning and from-scratch are also run on **10% of the labels** (`--data.init_args.label_fraction 0.1`),
where pre-training is expected to matter most. Each classification run is evaluated on the STL-10 test
set with the checkpoint that has the best `val/acc`.

### Results

Pending: runs are in progress on Kaggle. Test accuracy will be reported here.

| Protocol | Random init | MAE init |
| --- | --- | --- |
| Linear probe | – | – |
| Fine-tune, 100% labels | – | – |
| Fine-tune, 10% labels | – | – |

### SP vs muP

`scripts/mup_sweep.py` runs a short MAE pre-training over a grid of widths (128 to 512) × learning
rates, once with the standard parametrization and once with muP. With SP the best learning rate should
drift as the model widens; with muP it should stay put, so a rate tuned on a narrow model transfers to
a wide one. `scripts/plot_mup_sweep.py` draws the loss-vs-lr curves from W&B.

---

# Configuration

Pre-training (`configs/stl10/pretrain.yaml`):

| Hyperparameter | Value |
| --- | --- |
| Image size / patch size | 96×96 / 8×8 (144 patches) |
| Mask ratio | 75% |
| Encoder | ViT-S: depth 12, dim 384, 6 heads |
| Decoder | depth 4, dim 256, 8 heads |
| Positional embeddings | fixed 2D sin-cos |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.05 |
| Learning rate | 1.5e-4 × global batch / 256 |
| Schedule | 20 warm-up epochs, then cosine |
| Epochs / batch size | 200 / 256 |

Parameters: **21.4M** in the encoder, **3.3M** in the decoder, **24.7M** in total.

The global batch is computed from the trainer (devices × batch × gradient accumulation), so the same
config gives the same recipe on one GPU or on Kaggle's 2×T4.

---

# Project Structure

```text
mae-from-scratch/
├── pyproject.toml              # package `maevit`, CLI entry point `maevit`
├── configs/stl10/              # one YAML per experiment
│   ├── pretrain.yaml
│   ├── linear_probe.yaml
│   ├── linear_probe_random.yaml
│   ├── finetune.yaml
│   ├── scratch.yaml
│   └── mup/width_sweep.yaml
├── docs/architecture.md        # design, with class and sequence diagrams
├── notebooks/
│   ├── kaggle_benchmark.ipynb  # runs the benchmark on Kaggle GPUs
│   └── mae_from_scratch.ipynb  # v1: the original Flowers102 notebook
├── scripts/
│   ├── mup_sweep.py
│   └── plot_mup_sweep.py
├── src/maevit/
│   ├── cli.py                  # LightningCLI
│   ├── ops.py                  # patchify, unpatchify, sin-cos embeddings
│   ├── models/                 # pure PyTorch
│   │   ├── base.py             #   Backbone interface
│   │   ├── layers.py           #   attention, MLP, block, Readout
│   │   ├── vit.py              #   ViTEncoder (save_pretrained / from_pretrained)
│   │   └── mae.py              #   RandomMasking, MAEDecoder, mae_loss
│   ├── methods/                # Lightning modules
│   │   ├── base.py             #   BaseModule, OptimConfig, lr pipeline
│   │   ├── mae.py              #   MAEPretrainer
│   │   ├── classification.py   #   ImageClassifier, LinearProbe, FineTune
│   │   ├── parametrization.py  #   StandardParametrization, MuP
│   │   └── callbacks.py        #   EncoderCheckpoint, ReconstructionLogger
│   └── data/                   # Lightning data modules
│       ├── base.py             #   VisionDataModule
│       ├── stl10.py            #   STL10Pretrain, STL10Classification
│       └── fake.py             #   FakeDataModule, for tests and smoke runs
└── tests/
    ├── test_models.py
    ├── test_methods.py
    └── test_configs.py         # every shipped config builds and runs a step
```

---

# How to Run

Install (Python ≥ 3.10):

```bash
pip install -e ".[dev]"
```

Pre-train, then evaluate:

```bash
maevit fit -c configs/stl10/pretrain.yaml          # writes runs/stl10/pretrain/encoder.pt
maevit fit -c configs/stl10/linear_probe.yaml
maevit fit -c configs/stl10/linear_probe_random.yaml
maevit fit -c configs/stl10/finetune.yaml
maevit fit -c configs/stl10/scratch.yaml
```

Any value in a config can be overridden from the command line, e.g.
`--trainer.max_epochs 50` or `--data.init_args.batch_size 128`. Runs log to Weights & Biases
(`wandb login` first, or `--trainer.logger false`).

Smoke test on fake data, no download needed:

```bash
maevit fit -c configs/stl10/pretrain.yaml --data maevit.data.FakeDataModule --data.image_size 96 \
    --trainer.logger false --trainer.max_epochs 1 --trainer.limit_train_batches 2 --trainer.limit_val_batches 1
```

On Kaggle, open `notebooks/kaggle_benchmark.ipynb` and pick a `STAGE` (`pretrain`, `evaluate` or `mup`).

Use the pre-trained encoder in another project:

```python
from maevit.models import ViTEncoder

encoder = ViTEncoder.from_pretrained("runs/stl10/pretrain/encoder.pt")
features = encoder(images)          # (B, 384): the [CLS] embedding
```

Tests:

```bash
pytest
ruff check src tests scripts
```

---

# Results (v1: Oxford Flowers102)

The first version of this project, a single notebook (`notebooks/mae_from_scratch.ipynb`), was trained on **Oxford Flowers102**:

* 8,189 images
* Resolution: 224×224, patches 16×16
* Encoder depth 12, dim 512; decoder depth 4, dim 256 (~41.9M parameters)
* 200 epochs of self-supervised pretraining, batch size 32

The model reconstructs the global structure and color of masked flowers using only 25% of visible patches as context.
The checkpoint (`mae_flowers_epoch200.pt`) is available on
[Kaggle](https://www.kaggle.com/zanteniwajdi/notebooka882fa1462/output).

### Reconstruction Example 1

![Reconstruction 1](assets/reconstructions_flowers_01.png)

### Reconstruction Example 2

![Reconstruction 2](assets/reconstructions_flowers_02.jpg)

### Reconstruction Example 3

![Reconstruction 3](assets/reconstructions_flowers_03.png)

---

# Future Work

* Report the STL-10 benchmark and the muP sweep.
* Study different masking ratios.
* Experiment with Rotary Positional Embeddings (RoPE).
* Train on larger datasets (Tiny ImageNet, ImageNet) and scale to ViT-Base.

---

# References

* He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2021).

  **Masked Autoencoders Are Scalable Vision Learners**

  https://arxiv.org/abs/2111.06377

* Yang, G., Hu, E. J., et al. (2022).

  **Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer**

  https://arxiv.org/abs/2203.03466

---

# Author

**Wajdi Zanteni**

Second-Year Engineering Student at Sup'Com
Training Manager at MLS Machine Learning Sup'Com
