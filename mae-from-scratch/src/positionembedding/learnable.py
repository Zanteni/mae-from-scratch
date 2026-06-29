import torch
class LearnablePosEmbedding(torch.nn.Module):
    def __init__(self, num_patches, embed_dim):
        super().__init__()

        self.num_patches = num_patches
        self.embed_dim = embed_dim

        self.pos_embed = torch.nn.Parameter(
            torch.zeros(1, num_patches, embed_dim)
        )

    def forward(self):
        return self.pos_embed