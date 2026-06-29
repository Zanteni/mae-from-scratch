import torch
import torch.nn as nn


class RandomMasking(nn.Module):
    def __init__(self, mask_ratio=0.75):
        super().__init__()
        self.mask_ratio = mask_ratio

    def forward(self, x):
        """
        x: (B, N, D)

        Returns
        -------
        x_masked   : (B, N_keep, D)
        mask       : (B, N)
                     0 -> visible
                     1 -> masked
        ids_restore: (B, N)
        """
        B, N, D = x.shape

        N_keep = int(N * (1 - self.mask_ratio))

        # Generate random noise
        noise = torch.rand(B, N, device=x.device)

        # Shuffle indices according to the noise
        ids_shuffle = torch.argsort(noise, dim=1)

        # Inverse permutation
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # Keep the first N_keep patches
        ids_keep = ids_shuffle[:, :N_keep]

        # Gather visible patches
        index = ids_keep.unsqueeze(-1).expand(-1, -1, D)

        x_masked = torch.gather(
            x,
            dim=1,
            index=index
        )

        # Build binary mask
        mask = torch.ones(B, N, device=x.device)
        mask[:, :N_keep] = 0

        # Unshuffle mask to original order
        mask = torch.gather(
            mask,
            dim=1,
            index=ids_restore
        )

        return x_masked, mask, ids_restore