import torch
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.mae import MAE
from engine.loss import mae_loss
from data.dataset import get_dataloader


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for step, (imgs, _) in enumerate(loader):
        imgs = imgs.to(device)

        _, pred, mask = model(imgs)
        target        = model.patchify(imgs)
        loss          = mae_loss(pred, target, mask)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if step % 10 == 0:
            print(f"  step {step:4d} | loss {loss.item():.4f}")

    return total_loss / len(loader)


def train(
    data_root  = "./data",
    epochs     = 200,
    batch_size = 64,
    lr         = 1.5e-4,
    img_size   = 224,
    patch_size = 16,
    mask_ratio = 0.75,
    device     = None,
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")

    # ── model ──────────────────────────────────────────────────────────────────
    model = MAE(
        img_size          = img_size,
        patch_size        = patch_size,
        in_channels       = 3,
        encoder_embed_dim = 512,
        encoder_depth     = 12,
        encoder_num_heads = 8,
        decoder_embed_dim = 256,
        decoder_depth     = 4,
        decoder_num_heads = 8,
        mask_ratio        = mask_ratio,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters : {total_params / 1e6:.1f}M")

    # ── optimizer ──────────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr           = lr,
        weight_decay = 0.05,
        betas        = (0.9, 0.95),
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max = epochs,
    )

    # ── data ───────────────────────────────────────────────────────────────────
    loader = get_dataloader(
        root       = data_root,
        batch_size = batch_size,
        img_size   = img_size,
    )

    print(f"Steps/epoch : {len(loader)}")

    # ── train loop ─────────────────────────────────────────────────────────────
    for epoch in range(epochs):
        avg_loss = train_one_epoch(model, loader, optimizer, device)
        scheduler.step()

        print(
            f"Epoch {epoch+1:3d}/{epochs} | "
            f"avg loss {avg_loss:.4f} | "
            f"lr {scheduler.get_last_lr()[0]:.2e}"
        )

        if (epoch + 1) % 20 == 0:
            ckpt_path = f"checkpoints/mae_flowers_epoch{epoch+1}.pt"
            torch.save({
                "epoch"     : epoch + 1,
                "model"     : model.state_dict(),
                "optimizer" : optimizer.state_dict(),
                "scheduler" : scheduler.state_dict(),
            }, ckpt_path)
            print(f"  checkpoint saved → {ckpt_path}")


if __name__ == "__main__":
    train()