import pytest
import torch

from maevit.models import MAEDecoder, RandomMasking, ViTEncoder, mae_loss
from maevit.ops import patchify, sincos_pos_embed_2d, unpatchify


@pytest.fixture
def encoder() -> ViTEncoder:
    return ViTEncoder(image_size=32, patch_size=4, embed_dim=64, depth=2, num_heads=4)


def test_patchify_roundtrip_and_order():
    images = torch.randn(2, 3, 32, 32)
    patches = patchify(images, 4)
    assert patches.shape == (2, 64, 48)
    assert torch.equal(unpatchify(patches, 4, 32), images)
    # second patch is the second 4x4 block of the first row
    assert torch.equal(patches[0, 1].view(3, 4, 4), images[0, :, :4, 4:8])


def test_sincos_pos_embed():
    pe = sincos_pos_embed_2d(64, 8)
    assert pe.shape == (1, 65, 64)
    assert torch.all(pe[0, 0] == 0)
    assert pe[0, 1:].unique(dim=0).shape[0] == 64  # every position is distinct


def test_random_masking():
    tokens = torch.randn(4, 64, 8)
    visible, mask, ids_restore = RandomMasking(0.75)(tokens)
    assert visible.shape == (4, 16, 8)
    assert torch.all(mask.sum(1) == 48)
    # visible tokens are exactly the unmasked ones
    for b in range(4):
        kept = tokens[b, mask[b] == 0]
        assert torch.equal(kept.sort(0).values, visible[b].sort(0).values)
    assert torch.equal(ids_restore.sort(1).values, torch.arange(64).expand(4, -1))


def test_encoder_shapes_and_distinct_init(encoder):
    images = torch.randn(2, 3, 32, 32)
    assert encoder(images).shape == (2, 64)
    assert encoder.forward_features(images).shape == (2, 65, 64)
    layers = encoder.blocks.layers
    assert not torch.equal(layers[0].linear1.weight, layers[1].linear1.weight)


def test_encoder_layer_ids(encoder):
    assert encoder.layer_id("cls_token") == 0
    assert encoder.layer_id("patch_embed.weight") == 0
    assert encoder.layer_id("blocks.layers.1.linear1.weight") == 2
    assert encoder.layer_id("blocks.norm.weight") == 3


def test_save_and_load_pretrained(encoder, tmp_path):
    path = tmp_path / "runs" / "not_created_yet" / "encoder.pt"  # as on Kaggle, when W&B owns the checkpoints
    encoder.save_pretrained(path)
    loaded = ViTEncoder.from_pretrained(path).eval()
    images = torch.randn(2, 3, 32, 32)
    assert torch.allclose(loaded(images), encoder.eval()(images))


def test_decoder_and_loss(encoder):
    images = torch.randn(2, 3, 32, 32)
    visible, mask, ids_restore = RandomMasking(0.75)(encoder.tokenize(images))
    decoder = MAEDecoder(grid_size=8, patch_dim=48, encoder_dim=64, embed_dim=32, depth=1, num_heads=4)
    pred = decoder(encoder.encode(visible), ids_restore)
    assert pred.shape == (2, 64, 48)
    loss = mae_loss(pred, images, mask, patch_size=4)
    loss.backward()
    assert loss.ndim == 0 and encoder.cls_token.grad is not None


def test_loss_ignores_visible_patches():
    images = torch.randn(1, 3, 8, 8)
    target = torch.nn.functional.layer_norm(patchify(images, 4), (48,), eps=1e-6)
    mask = torch.tensor([[1.0, 0, 0, 0]])
    pred = target.clone()
    pred[0, 1:] += 100  # errors on visible patches only
    assert mae_loss(pred, images, mask, 4) < 1e-6
