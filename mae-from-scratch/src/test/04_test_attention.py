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

from layers.attention import MultiHeadAttention


def test_output_shape():
    B = 2
    N = 49
    D = 768

    x = torch.randn(B, N, D)

    attn = MultiHeadAttention(
        embed_dim=D,
        num_heads=12
    )

    y = attn(x)

    assert y.shape == (B, N, D)

    print("[OK] Output shape test passed")


def test_parameter_registration():
    attn = MultiHeadAttention(
        embed_dim=768,
        num_heads=12
    )

    params = list(attn.parameters())

    assert len(params) > 0

    print("[OK] Parameter registration test passed")


def test_gradient_flow():
    B = 2
    N = 49
    D = 768

    x = torch.randn(B, N, D)

    attn = MultiHeadAttention(
        embed_dim=D,
        num_heads=12
    )

    y = attn(x)

    loss = y.mean()
    loss.backward()

    assert attn.q.weight.grad is not None
    assert attn.k.weight.grad is not None
    assert attn.v.weight.grad is not None
    assert attn.proj.weight.grad is not None

    print("[OK] Gradient flow test passed")


def test_optimizer_update():
    B = 2
    N = 49
    D = 768

    x = torch.randn(B, N, D)

    attn = MultiHeadAttention(
        embed_dim=D,
        num_heads=12
    )

    optimizer = torch.optim.AdamW(
        attn.parameters(),
        lr=1e-3
    )

    before = attn.q.weight.clone()

    y = attn(x)

    loss = y.mean()

    loss.backward()
    optimizer.step()

    after = attn.q.weight

    assert not torch.equal(before, after)

    print("[OK] Optimizer update test passed")


def test_variable_sequence_length():
    B = 2
    D = 768

    for N in [1, 16, 49, 196]:
        x = torch.randn(B, N, D)

        attn = MultiHeadAttention(
            embed_dim=D,
            num_heads=12
        )

        y = attn(x)

        assert y.shape == (B, N, D)

    print("[OK] Variable sequence length test passed")


def test_invalid_num_heads():
    try:
        MultiHeadAttention(
            embed_dim=768,
            num_heads=11
        )

        raise AssertionError(
            "Expected AssertionError"
        )

    except AssertionError:
        print("[OK] Invalid num_heads test passed")


if __name__ == "__main__":
    print("===== MULTI-HEAD ATTENTION TESTS =====")

    test_output_shape()
    test_parameter_registration()
    test_gradient_flow()
    test_optimizer_update()
    test_variable_sequence_length()
    test_invalid_num_heads()

    print("\nALL TESTS PASSED ")