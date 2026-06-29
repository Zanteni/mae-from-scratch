import torch
import  sys,os
import torch

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)
from layers.mlp import MLP

def test_output_shape():
    B, N, D = 2, 49, 768

    x = torch.randn(B, N, D)

    mlp = MLP(
        embed_dim=D,
        mlp_ratio=4.0
    )

    y = mlp(x)

    assert y.shape == (B, N, D)

    print("[OK] Output shape test passed")


def test_parameter_registration():
    mlp = MLP(
        embed_dim=768,
        mlp_ratio=4.0
    )

    params = list(mlp.parameters())

    assert len(params) > 0

    print("[OK] Parameter registration test passed")


def test_gradient_flow():
    B, N, D = 2, 49, 768

    x = torch.randn(B, N, D)

    mlp = MLP(
        embed_dim=D,
        mlp_ratio=4.0
    )

    y = mlp(x)

    loss = y.mean()
    loss.backward()

    for p in mlp.parameters():
        assert p.grad is not None

    print("[OK] Gradient flow test passed")


def test_optimizer_update():
    B, N, D = 2, 49, 768

    x = torch.randn(B, N, D)

    mlp = MLP(
        embed_dim=D,
        mlp_ratio=4.0
    )

    optimizer = torch.optim.Adam(
        mlp.parameters(),
        lr=1e-3
    )

    before = next(
        mlp.parameters()
    ).clone()

    y = mlp(x)

    loss = y.mean()

    loss.backward()
    optimizer.step()

    after = next(
        mlp.parameters()
    )

    assert not torch.equal(before, after)

    print("[OK] Optimizer update test passed")


def test_variable_sequence_length():
    D = 768

    mlp = MLP(
        embed_dim=D,
        mlp_ratio=4.0
    )

    for N in [1, 16, 49, 196]:
        x = torch.randn(2, N, D)

        y = mlp(x)

        assert y.shape == (2, N, D)

    print("[OK] Variable sequence length test passed")


def test_hidden_dimension():
    D = 768
    ratio = 4.0

    mlp = MLP(
        embed_dim=D,
        mlp_ratio=ratio
    )

    hidden_dim = int(D * ratio)

    first_linear = mlp.net[0]

    assert first_linear.out_features == hidden_dim

    print("[OK] Hidden dimension test passed")


if __name__ == "__main__":
    print("===== MLP TESTS =====")

    test_output_shape()
    test_parameter_registration()
    test_gradient_flow()
    test_optimizer_update()
    test_variable_sequence_length()
    test_hidden_dimension()

    print("\nALL TESTS PASSED ")