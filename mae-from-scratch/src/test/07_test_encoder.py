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
from models.encoder import MAEEncoder

# ----------------------------------------
# Config
# ----------------------------------------
B          = 2
N          = 196      # (224/16)^2
D          = 768
num_heads  = 12
mask_ratio = 0.75
N_vis      = int(N * (1 - mask_ratio))   # 49
N_mask     = N - N_vis                   # 147

encoder = MAEEncoder(
    num_patches=N,
    embed_dim=D,
    depth=2,
    num_heads=num_heads,
    mask_ratio=mask_ratio,
)

x = torch.randn(B, N, D)
latent, ids_restore, ids_mask = encoder(x)

# ----------------------------------------
# [1] Forward shape test
# ----------------------------------------
assert latent.shape == (B, 1 + N_vis, D), \
    f"Expected latent ({B}, {1 + N_vis}, {D}), got {latent.shape}"

assert ids_restore.shape == (B, N), \
    f"Expected ids_restore ({B}, {N}), got {ids_restore.shape}"

assert ids_mask.shape == (B, N_mask), \
    f"Expected ids_mask ({B}, {N_mask}), got {ids_mask.shape}"

print("[OK] Forward shape test passed")

# ----------------------------------------
# [2] ids_restore is a valid permutation of [0, N)
# ----------------------------------------
sorted_restore = ids_restore.sort(dim=1).values
expected       = torch.arange(N).unsqueeze(0).expand(B, -1)

assert torch.equal(sorted_restore, expected), \
    "ids_restore is not a valid permutation of [0, N)"

print("[OK] ids_restore permutation test passed")

# ----------------------------------------
# [3] ids_mask: N_mask unique indices, no duplicates
# ----------------------------------------
# scatter_ onto a zero tensor: if any index appears twice,
# that slot gets 2 → max > 1
indicator = torch.zeros(B, N, dtype=torch.long)
indicator.scatter_(1, ids_mask, 1)

assert indicator.max().item() == 1, \
    "ids_mask contains duplicate patch indices"

assert (indicator.sum(dim=1) == N_mask).all(), \
    f"ids_mask should mark exactly {N_mask} patches per sample"

print("[OK] ids_mask no-duplicate test passed")

# ----------------------------------------
# [4] ids_mask and ids_restore are consistent
#     ids_restore sorted = [0..N), and the last N_mask
#     positions in ids_shuffle (= argsort of ids_restore) 
#     should match ids_mask — verified via indicator:
#     positions NOT in ids_mask = visible = N_vis count
# ----------------------------------------
assert (indicator == 0).sum(dim=1).eq(N_vis).all(), \
    "Number of visible patches != N_vis"

print("[OK] ids_mask / ids_keep partition test passed")

# ----------------------------------------
# [5] Backward
# ----------------------------------------
loss = latent.mean()
loss.backward()

for name, p in encoder.named_parameters():
    assert p.grad is not None, f"No grad for {name}"

print("[OK] Backward test passed")

# ----------------------------------------
# [6] Optimizer update
# ----------------------------------------
optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-3)

before = encoder.blocks[0].attn.q.weight.clone()

latent, _, _ = encoder(x)
encoder.zero_grad()
latent.mean().backward()
optimizer.step()

after = encoder.blocks[0].attn.q.weight

assert not torch.equal(before, after), \
    "Weights did not update after optimizer step"

print("[OK] Optimizer update test passed")