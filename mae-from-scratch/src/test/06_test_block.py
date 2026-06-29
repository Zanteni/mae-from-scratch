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
x = torch.randn(2, 49, 768)
from layers.block import Block
block = Block(
    embed_dim=768,
    num_heads=12
)

y = block(x)

assert y.shape == x.shape
loss = y.mean()
loss.backward()

for p in block.parameters():
    assert p.grad is not None


optimizer = torch.optim.Adam(
    block.parameters(),
    lr=1e-3
)

# Save a copy
before = block.attn.q.weight.clone()

# Forward
y = block(x)
loss = y.mean()

# Backward
loss.backward()

# Update
optimizer.step()

# After update
after = block.attn.q.weight

assert not torch.equal(before, after)

print("[OK] Optimizer update test passed")