import torch

class Mask_Generator(torch.nn.Module):
    def __init__(self, num_patches: int, context_token_count: int, target_token_count: int):
        super().__init__()

        assert context_token_count + target_token_count <= num_patches

        self.num_patches = num_patches
        self.context_token_count = context_token_count
        self.target_token_count = target_token_count

    def forward(self, batch_size: int, device):

        indices = torch.stack([torch.randperm(self.num_patches, device = device) for _ in range(batch_size)])

        context_indices = indices[:, :self.context_token_count]

        target_indices = indices[:, self.context_token_count: self.context_token_count + self.target_token_count]

        return context_indices, target_indices