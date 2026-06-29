import torch


def mae_loss(pred, target, mask):
    """
    MAE reconstruction loss.

    Args:
        pred   : (B, N, patch_dim)
        target : (B, N, patch_dim)
        mask   : (B, N), 1 = masked, 0 = visible

    Returns:
        loss : scalar
    """

    # ----------------------------------------
    # Normalize each patch independently
    # ----------------------------------------
    mean = target.mean(
        dim=-1,
        keepdim=True
    )

    var = target.var(
        dim=-1,
        keepdim=True,
        unbiased=False
    )

    target = (target - mean) / (var + 1e-6).sqrt()

    # ----------------------------------------
    # MSE per patch
    # ----------------------------------------
    loss = (pred - target) ** 2
    loss = loss.mean(dim=-1)

    # ----------------------------------------
    # Average over masked patches only
    # ----------------------------------------
    loss = (loss * mask).sum() / mask.sum()

    return loss