import torch
import sys, os

sys.path.insert(
    0,
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

from models.decoder import MAEDecoder

# ----------------------------------------
# Config
# ----------------------------------------
B             = 2
N             = 196
mask_ratio    = 0.75
N_vis         = int(N * (1 - mask_ratio))   # 49
N_mask        = N - N_vis                   # 147
D_enc         = 768
D_dec         = 512
patch_size    = 16
in_channels   = 3
patch_dim     = patch_size * patch_size * in_channels   # 768

decoder = MAEDecoder(
    num_patches=N,
    encoder_embed_dim=D_enc,
    decoder_embed_dim=D_dec,
    depth=2,
    num_heads=16,
    patch_size=patch_size,
    in_channels=in_channels,
)

# Fake encoder output: cls + visible patches
latent = torch.randn(B, 1 + N_vis, D_enc)

# Fake ids_restore: random valid permutation
ids_restore = torch.stack([
    torch.randperm(N) for _ in range(B)
])

# ----------------------------------------
# [1] Forward shape test
# ----------------------------------------
pred = decoder(latent, ids_restore)

assert pred.shape == (B, N, patch_dim), \
    f"Expected pred ({B}, {N}, {patch_dim}), got {pred.shape}"

print("[OK] Forward shape test passed")

# ----------------------------------------
# [2] pred covers all N patches (not just visible)
# ----------------------------------------
assert pred.shape[1] == N, \
    "Decoder must predict all N patches, not just masked ones"

print("[OK] Full sequence prediction test passed")

# ----------------------------------------
# [3] Backward
# ----------------------------------------
loss = pred.mean()
loss.backward()

for name, p in decoder.named_parameters():
    assert p.grad is not None, f"No grad for {name}"

print("[OK] Backward test passed")

# ----------------------------------------
# [4] Optimizer update
# ----------------------------------------
optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-3)

before = decoder.blocks[0].attn.q.weight.clone()

pred = decoder(latent, ids_restore)
decoder.zero_grad()
pred.mean().backward()
optimizer.step()

after = decoder.blocks[0].attn.q.weight

assert not torch.equal(before, after), \
    "Weights did not update after optimizer step"

print("[OK] Optimizer update test passed")

# ----------------------------------------
# [5] mask_token is actually used
#     — grad must flow into it
# ----------------------------------------
decoder.zero_grad()
pred = decoder(latent, ids_restore)
pred.mean().backward()

assert decoder.mask_token.grad is not None, \
    "mask_token has no gradient — it may not be used in forward"

print("[OK] mask_token gradient test passed")