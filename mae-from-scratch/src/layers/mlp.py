import torch


class MLP(torch.nn.Module):
    def __init__(
        self,
        embed_dim,
        mlp_ratio=4.0,
        drop=0.0
    ):
        super().__init__()

        hidden_dim = int(embed_dim * mlp_ratio)

        self.net = torch.nn.Sequential(
            torch.nn.Linear(embed_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(drop),
            torch.nn.Linear(hidden_dim, embed_dim),
            torch.nn.Dropout(drop)
        )

    def forward(self, x):
        return self.net(x)