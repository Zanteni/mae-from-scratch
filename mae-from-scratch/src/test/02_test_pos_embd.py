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
from positionembedding.learnable import LearnablePosEmbedding


def test_shape():
    B = 10

    x = torch.randn(B, 196, 768)
    pos = LearnablePosEmbedding(196, 768)

    y = x + pos()

    assert y.shape == (10, 196, 768)

    print("[OK] Shape test passed")


def test_parameter_registration():
    pos = LearnablePosEmbedding(196, 768)

    params = list(pos.parameters())

    assert len(params) == 1
    assert params[0].shape == (1, 196, 768)

    print("[OK] Parameter registration test passed")


def test_gradient_flow():
    B = 10

    x = torch.randn(B, 196, 768)

    pos = LearnablePosEmbedding(196, 768)

    y = x + pos()

    loss = y.mean()
    loss.backward()

    assert pos.pos_embed.grad is not None
    assert pos.pos_embed.grad.shape == (1, 196, 768)

    print("[OK] Gradient flow test passed")


def test_optimizer_update():
    pos = LearnablePosEmbedding(196, 768)

    optimizer = torch.optim.Adam(
        pos.parameters(),
        lr=1e-3,
    )

    before = pos.pos_embed.clone()

    loss = pos().mean()

    loss.backward()
    optimizer.step()

    after = pos.pos_embed

    assert not torch.equal(before, after)

    print("[OK] Optimizer update test passed")


if __name__ == "__main__":
    print("===== LEARNABLE POSITIONAL EMBEDDING TESTS =====")

    test_shape()
    test_parameter_registration()
    test_gradient_flow()
    test_optimizer_update()

    print("\nALL TESTS PASSED ")