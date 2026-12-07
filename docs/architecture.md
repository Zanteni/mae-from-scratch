# Architecture

This document justifies the structure of `maevit` with UML diagrams (Mermaid, rendered by GitHub).
Three rules drive the design:

1. **One responsibility per layer.** `models` is pure PyTorch (what computes), `methods` is
   Lightning (what is optimised, how, and what is logged), `data` is Lightning (what is fed).
   `cli` only wires them together from a YAML file.
2. **Variation through subclasses, not `if` statements.** Every "kind of experiment" is a
   subclass selected by `class_path` in a config. The trainer, the CLI and the base classes
   never ask *which* experiment they are running.
3. **The encoder is the product.** Pre-training ends with `encoder.pt`, a self-describing file
   (`ViTEncoder.from_pretrained`) that any other project can load without Lightning.

## 1. Packages

```mermaid
flowchart LR
    cli["maevit.cli<br/><i>LightningCLI</i>"] --> methods
    cli --> data
    subgraph methods["maevit.methods (Lightning)"]
        base["BaseModule"]
        param["Parametrization"]
    end
    subgraph data["maevit.data (Lightning)"]
        vdm["VisionDataModule"]
    end
    subgraph models["maevit.models (pure PyTorch)"]
        backbone["Backbone / ViTEncoder"]
        mae["MAEDecoder, RandomMasking, mae_loss"]
    end
    methods --> models
    models --> ops["maevit.ops<br/>patchify, unpatchify, sincos"]
    downstream["your future project"] -. "pip install maevit<br/>ViTEncoder.from_pretrained" .-> models
```

`maevit.models` never imports Lightning, so reusing the encoder costs only `torch`.

## 2. Class diagram

```mermaid
classDiagram
    direction TB

    class Backbone {
        <<abstract>>
        +embed_dim: int
        +num_layers: int
        +forward(images)* Tensor
        +layer_id(param_name) int
    }
    class ViTEncoder {
        +config: dict
        +tokenize(images) Tensor
        +encode(tokens) Tensor
        +forward_features(images) Tensor
        +forward(images) Tensor
        +save_pretrained(path) None
        +from_pretrained(path)$ ViTEncoder
    }
    Backbone <|-- ViTEncoder

    class MAEDecoder {
        +mask_token
        +forward(latent, ids_restore) Tensor
    }
    class RandomMasking {
        +mask_ratio: float
        +forward(tokens) tuple
    }
    class Readout {
        +multiplier: float
    }
    MAEDecoder *-- Readout : head

    class Parametrization {
        <<abstract>>
        +readout_multiplier(width) float
        +lr_scales(model, width) dict
    }
    class StandardParametrization
    class MuP {
        +base_width: int
    }
    Parametrization <|-- StandardParametrization
    Parametrization <|-- MuP

    class BaseModule {
        <<abstract>>
        +optim: OptimConfig
        +parametrization: Parametrization
        +width()* int
        +shared_step(batch, stage)* dict
        +training_step(batch, idx) Tensor
        +validation_step(batch, idx)
        +test_step(batch, idx)
        +lr_scale(name) float
        +param_groups() list
        +configure_optimizers() dict
    }
    class MAEPretrainer {
        +encoder: ViTEncoder
        +decoder: MAEDecoder
        +masking: RandomMasking
        +reconstruct(images) tuple
        +configure_callbacks() list
    }
    class ImageClassifier {
        +backbone: Backbone
        +head: Readout
        +build_head(dim, n) Module
        +features(images) Tensor
        +predict_step(batch, idx) Tensor
    }
    class LinearProbe {
        +build_head(dim, n) Sequential
        +features(images) Tensor
        +train(mode) LinearProbe
    }
    class FineTune {
        +layer_decay: float
        +lr_scale(name) float
    }
    BaseModule <|-- MAEPretrainer
    BaseModule <|-- ImageClassifier
    ImageClassifier <|-- LinearProbe
    ImageClassifier <|-- FineTune
    BaseModule o-- Parametrization
    MAEPretrainer *-- ViTEncoder
    MAEPretrainer *-- MAEDecoder
    MAEPretrainer *-- RandomMasking
    ImageClassifier o-- Backbone
    ImageClassifier *-- Readout

    class VisionDataModule {
        <<abstract>>
        +batch_size: int
        +num_workers: int
        +mean: tuple
        +std: tuple
        +setup(stage)*
        +denormalize(images) Tensor
        +train_dataloader() DataLoader
        +val_dataloader() DataLoader
        +test_dataloader() DataLoader
    }
    class STL10Base {
        +prepare_data()
        +train_transform(min_scale, randaugment_ops) Transform
        +eval_transform() Transform
    }
    class STL10Pretrain
    class STL10Classification {
        +label_fraction: float
        +val_fraction: float
    }
    class FakeDataModule
    VisionDataModule <|-- STL10Base
    STL10Base <|-- STL10Pretrain
    STL10Base <|-- STL10Classification
    VisionDataModule <|-- FakeDataModule
```

### Where the polymorphism is, and why

| Extension point | Base | Implementations | What varies without an `if` |
| --- | --- | --- | --- |
| Encoder | `Backbone` | `ViTEncoder` | Downstream tasks depend on `forward -> (B, D)`, `embed_dim`, `layer_id` only. A CNN or another ViT plugs in unchanged. |
| Training objective | `BaseModule.shared_step` | `MAEPretrainer`, `ImageClassifier` | The loss and the metrics. Logging, optimiser, schedule and lr scaling are shared. |
| Which parameters train, at which lr | `BaseModule.lr_scale` / `param_groups`, `ImageClassifier.build_head` / `features` | `LinearProbe` (frozen backbone, BN head), `FineTune` (layer-wise decay) | The evaluation protocol. |
| Width scaling | `Parametrization` | `StandardParametrization`, `MuP` | Readout multiplier and per-parameter lr. |
| Data | `VisionDataModule.setup` | `STL10Pretrain`, `STL10Classification`, `FakeDataModule` | Splits and transforms. |
| Per-method artefacts | `LightningModule.configure_callbacks` | MAE: `EncoderCheckpoint`, `ReconstructionLogger` | The method declares its own outputs, so configs don't have to. |

"Training from scratch" is deliberately **not** a class. It is `FineTune` given a randomly
initialised `ViTEncoder`, so the only difference from MAE fine-tuning is the initialisation.
That is exactly the variable the benchmark is meant to isolate.

## 3. Sequence: one MAE training step

```mermaid
sequenceDiagram
    participant T as Lightning Trainer
    participant M as MAEPretrainer
    participant E as ViTEncoder
    participant R as RandomMasking
    participant D as MAEDecoder

    T->>M: training_step(batch)
    M->>M: shared_step(batch, "train")
    M->>E: tokenize(images)
    E-->>M: tokens (B, N, D) + pos
    M->>R: masking(tokens)
    R-->>M: visible (B, N/4, D), mask, ids_restore
    M->>E: encode(visible)
    E-->>M: latent (B, 1+N/4, D)
    M->>D: decoder(latent, ids_restore)
    D-->>M: pred (B, N, P*P*C)
    M->>M: mae_loss(pred, images, mask)
    M-->>T: {"loss"} (logged as train/loss)
    T->>T: backward, AdamW step, LambdaLR step
```

The encoder runs on 25% of the tokens. That is why MAE is cheap, and why `ViTEncoder` exposes
`tokenize` and `encode` separately instead of a single forward.

## 4. Sequence: the benchmark workflow

```mermaid
sequenceDiagram
    actor U as User / Kaggle
    participant CLI as maevit CLI
    participant W as W&B
    participant FS as runs/

    U->>CLI: maevit fit -c configs/stl10/pretrain.yaml
    CLI->>W: config + train/val loss + reconstructions
    CLI->>FS: checkpoints/last.ckpt, encoder.pt
    par same protocol, different initialisation
        U->>CLI: fit -c linear_probe.yaml (encoder.pt)
        U->>CLI: fit -c linear_probe_random.yaml
        U->>CLI: fit -c finetune.yaml (encoder.pt)
        U->>CLI: fit -c scratch.yaml
    end
    CLI->>CLI: test_after_fit: test(best ckpt by val/acc)
    CLI->>W: test/acc per run (group "stl10")
```

## 5. Learning-rate pipeline

```
lr(param, step) = base_lr * global_batch / 256          (OptimConfig, MAE scaling rule)
                * parametrization.lr_scales[param]       (1 for SP, 1/width_mult for muP hidden matrices)
                * module.lr_scale(name)                  (layer_decay^(L+1-depth) in FineTune)
                * schedule(step)                         (linear warm-up, then cosine)
```

`global_batch` is computed from the trainer (devices × batch × accumulation), so the same YAML gives
the same recipe on a single P100 and on Kaggle's 2×T4.
