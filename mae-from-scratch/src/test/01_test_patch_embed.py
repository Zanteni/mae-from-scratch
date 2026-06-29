import sys
import os
import numpy as np
import torch

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)
from  components.patch_embed import PatchEmbed


def test_output_shape():
    B = 10

    x = torch.randn(B, 3, 224, 224)

    patch = PatchEmbed(
        img_size=224,
        patch_size=16,
        in_channels=3,
        embed_dim=768,
    )

    y = patch(x)

    assert y.shape == (10, 196, 768)

    print("[OK] Output shape test passed")


def test_num_patches():
    patch = PatchEmbed(
        img_size=224,
        patch_size=16,
        in_channels=3,
        embed_dim=768,
    )

    assert patch.num_patches == 196

    print("[OK] Number of patches test passed")


def test_parameter_registration():
    patch = PatchEmbed(
        img_size=224,
        patch_size=16,
        in_channels=3,
        embed_dim=768,
    )

    params = list(patch.parameters())

    assert len(params) > 0

    print("[OK] Parameter registration test passed")


def test_gradient_flow():
    x = torch.randn(2, 3, 224, 224)

    patch = PatchEmbed(
        img_size=224,
        patch_size=16,
        in_channels=3,
        embed_dim=768,
    )

    y = patch(x)

    loss = y.mean()
    loss.backward()

    assert patch.proj.weight.grad is not None

    print("[OK] Gradient flow test passed")


def test_optimizer_update():
    patch = PatchEmbed(
        img_size=224,
        patch_size=16,
        in_channels=3,
        embed_dim=768,
    )

    optimizer = torch.optim.Adam(
        patch.parameters(),
        lr=1e-3,
    )

    x = torch.randn(2, 3, 224, 224)

    before = patch.proj.weight.clone()

    y = patch(x)

    loss = y.mean()

    loss.backward()
    optimizer.step()

    after = patch.proj.weight

    assert not torch.equal(before, after)

    print("[OK] Optimizer update test passed")


if __name__ == "__main__":
    print("===== PATCH EMBEDDING TESTS =====")

    test_output_shape()
    test_num_patches()
    test_parameter_registration()
    test_gradient_flow()
    test_optimizer_update()

    print("\nALL TESTS PASSED ")