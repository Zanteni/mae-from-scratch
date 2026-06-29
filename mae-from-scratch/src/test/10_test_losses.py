import torch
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
from engine.loss import mae_loss

B = 2
N = 196
patch_dim = 768

pred = torch.randn(B, N, patch_dim, requires_grad=True)
target = torch.randn(B, N, patch_dim)

mask = torch.zeros(B, N)
mask[:, :147] = 1.0  # ~75% masked

loss = mae_loss(pred, target, mask)

print("Loss:", loss.item())

loss.backward()

assert loss.ndim == 0
assert pred.grad is not None

print("[OK] MAE loss test passed")