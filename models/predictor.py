import torch
from patch_embeddings import Sinusoidal_embedding


class Mask_Token(torch.nn.Module):
    def __init__(self, d_model: int):
        super().__init__()

        x = torch.rand(1, 1, d_model)
        torch.nn.init.normal_(x, mean=0.0, std=0.02)
        self.mask_token = torch.nn.Parameter(x)

    def forward(self, batch_size: int, num_patches: int):
        return self.mask_token.expand(batch_size, num_patches, -1)


class Positional_index(torch.nn.Module):
    def __init__(self, height, width, d_model):
        super().__init__()
        self.se = Sinusoidal_embedding(height, width, d_model)
    
    def forward(self, index: torch.Tensor):
        return self.se.pe[index, :]


