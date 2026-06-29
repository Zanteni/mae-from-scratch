import os
import sys
import random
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

from models.mae import MAE


print("===== MAE TESTS =====")

# --------------------------------------------------
# Create model
# --------------------------------------------------
model = MAE(
    img_size=32,
    patch_size=4,
    in_channels=3,
    encoder_embed_dim=256,
    encoder_depth=4,
    encoder_num_heads=4,
    decoder_embed_dim=128,
    decoder_depth=2,
    decoder_num_heads=4,
    mask_ratio=0.75,
)

# --------------------------------------------------
# Dummy batch
# --------------------------------------------------
B = 8
imgs = torch.randn(B, 3, 32, 32)

# --------------------------------------------------
# Forward
# --------------------------------------------------
loss, pred, mask = model(imgs)

# --------------------------------------------------
# Test 1: output shapes
# --------------------------------------------------
assert pred.shape == (B, 64, 48)
assert mask.shape == (B, 64)

print("[OK] Forward output shapes test passed")

# --------------------------------------------------
# Test 2: mask ratio
# --------------------------------------------------
mask_ratio = mask.sum() / mask.numel()

assert abs(mask_ratio.item() - 0.75) < 0.05

print("[OK] Mask ratio test passed")

# --------------------------------------------------
# Test 3: binary mask
# --------------------------------------------------
assert torch.all(
    (mask == 0) | (mask == 1)
)

print("[OK] Binary mask test passed")

# --------------------------------------------------
# Test 4: loss exists
# --------------------------------------------------
assert loss.item() > 0

print("[OK] Loss positive test passed")

# --------------------------------------------------
# Test 5: backward
# --------------------------------------------------
loss.backward()

has_grad = False

for p in model.parameters():
    if p.grad is not None:
        has_grad = True
        break

assert has_grad

print("[OK] Backward test passed")

# --------------------------------------------------
# Test 6: optimizer step
# --------------------------------------------------
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
)

before = next(model.parameters()).clone()

optimizer.step()

after = next(model.parameters())

assert not torch.equal(
    before,
    after
)

print("[OK] End-to-end optimizer update test passed")

# --------------------------------------------------
# Test 7: patchify
# --------------------------------------------------
patches = model.patchify(imgs)

assert patches.shape == (
    B,
    64,
    48,
)

print("[OK] patchify shape test passed")
# --------------------------------------------------
# Test 8: unpatchify shape
# --------------------------------------------------
patches = model.patchify(imgs)
reconstructed = model.unpatchify(patches)

assert reconstructed.shape == imgs.shape

print("[OK] unpatchify shape test passed")
# --------------------------------------------------
# Test 9: patchify + unpatchify identity
# --------------------------------------------------
patches = model.patchify(imgs)
reconstructed = model.unpatchify(patches)

assert torch.allclose(
    imgs,
    reconstructed,
    atol=1e-6,
)

print("[OK] patchify/unpatchify inverse test passed")
print("\nALL TESTS PASSED")

