import torch 
import os,sys
sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from components.masking import RandomMasking


def test_output_shapes():
    B = 10
    N = 196
    D = 768

    x = torch.randn(B, N, D)

    masker = RandomMasking(mask_ratio=0.75)

    x_masked, mask, ids_restore = masker(x)

    assert x_masked.shape == (B, 49, D)
    assert mask.shape == (B, N)
    assert ids_restore.shape == (B, N)

    print("[OK] Output shapes test passed")


def test_number_of_visible_and_masked_patches():
    B = 10
    N = 196
    D = 768

    x = torch.randn(B, N, D)

    masker = RandomMasking(mask_ratio=0.75)

    _, mask, _ = masker(x)

    # 147 masked patches
    assert (mask.sum(dim=1) == 147).all()

    # 49 visible patches
    assert ((mask == 0).sum(dim=1) == 49).all()

    print("[OK] Number of masked/visible patches test passed")


def test_mask_values():
    B = 4
    N = 196
    D = 768

    x = torch.randn(B, N, D)

    masker = RandomMasking(mask_ratio=0.75)

    _, mask, _ = masker(x)

    unique = torch.unique(mask)

    assert torch.all((unique == 0) | (unique == 1))

    print("[OK] Binary mask test passed")


def test_ids_restore_is_permutation():
    B = 4
    N = 196
    D = 768

    x = torch.randn(B, N, D)

    masker = RandomMasking(mask_ratio=0.75)

    _, _, ids_restore = masker(x)

    target = torch.arange(N)

    for b in range(B):
        sorted_idx = torch.sort(ids_restore[b]).values
        assert torch.equal(sorted_idx, target)

    print("[OK] ids_restore permutation test passed")


def test_mask_ratio_zero():
    B = 2
    N = 196
    D = 768

    x = torch.randn(B, N, D)

    masker = RandomMasking(mask_ratio=0.0)

    x_masked, mask, _ = masker(x)

    assert x_masked.shape == (B, N, D)
    assert mask.sum() == 0

    print("[OK] Zero masking test passed")


def test_mask_ratio_one():
    B = 2
    N = 196
    D = 768

    x = torch.randn(B, N, D)

    masker = RandomMasking(mask_ratio=1.0)

    x_masked, mask, _ = masker(x)

    assert x_masked.shape == (B, 0, D)
    assert mask.sum() == B * N

    print("[OK] Full masking test passed")


if __name__ == "__main__":
    print("===== RANDOM MASKING TESTS =====")

    test_output_shapes()
    test_number_of_visible_and_masked_patches()
    test_mask_values()
    test_ids_restore_is_permutation()
    test_mask_ratio_zero()
    test_mask_ratio_one()

    print("\nALL TESTS PASSED ")