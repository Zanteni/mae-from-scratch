"""Run every shipped config for a few steps on fake 96x96 images (no download, CPU).

This guarantees the YAML files and the code never drift apart.
"""

from pathlib import Path

import pytest

from maevit.cli import main

CONFIGS = Path(__file__).parents[1] / "configs" / "stl10"


def run(config: str, root: Path, *extra: str) -> None:
    main([
        "fit",
        "-c", str(CONFIGS / config),
        "--data", "maevit.data.FakeDataModule",
        "--data.image_size", "96",
        "--data.batch_size", "4",
        "--trainer.default_root_dir", str(root),
        "--trainer.logger", "false",
        "--trainer.callbacks", "[]",
        "--trainer.precision", "32",
        "--trainer.max_epochs", "1",
        "--trainer.limit_train_batches", "2",
        "--trainer.limit_val_batches", "1",
        "--trainer.limit_test_batches", "1",
        "--trainer.enable_progress_bar", "false",
        *extra,
    ])


@pytest.fixture(scope="module")
def pretrained(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("pretrain")
    run("pretrain.yaml", root, "--model.init_args.encoder.init_args.depth", "2")
    assert (root / "checkpoints" / "last.ckpt").exists()
    return root / "encoder.pt"


@pytest.mark.parametrize("config", ["linear_probe.yaml", "finetune.yaml"])
def test_downstream_from_pretrained(config, pretrained, tmp_path):
    run(config, tmp_path, "--model.init_args.backbone.init_args.path", str(pretrained))
    assert (tmp_path / "checkpoints" / "last.ckpt").exists()


@pytest.mark.parametrize("config", ["linear_probe_random.yaml", "scratch.yaml"])
def test_downstream_random_init(config, tmp_path):
    run(config, tmp_path, "--model.init_args.backbone.init_args.depth", "2")
    assert (tmp_path / "checkpoints" / "last.ckpt").exists()


@pytest.mark.parametrize("parametrization", ["maevit.methods.MuP", "maevit.methods.StandardParametrization"])
def test_mup_sweep_config(parametrization, tmp_path):
    run("mup/width_sweep.yaml", tmp_path, "--model.init_args.parametrization", parametrization)
