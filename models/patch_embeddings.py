import torch
import matplotlib.pyplot as plt
import yaml
from pathlib import Path

config_path = Path(__file__).parent.parent / "configs" / "vit.yaml"

with open(config_path, encoding="utf-8") as f:
    config = yaml.safe_load(f) or {}

d_model      = config['architecture']["small"]["d_model"]
patch_size   = config['architecture']["small"]["patch_size"]
num_channels = config['architecture']["small"]["num_channels"]
image_size   = config['architecture']["small"]["image_size"]


class Patch_Embedding(torch.nn.Module):
    def __init__(self, image_size: int, patch_size:int, 
                       num_channels: int, d_model: int):
        super().__init__()

        self.image_size       = image_size
        self.patch_size       = patch_size
        self.num_channels     = num_channels
        self.d_model          = d_model

        self.patch_projection = torch.nn.Conv2d(in_channels  = self.num_channels,
                                                out_channels = self.d_model,
                                                kernel_size  = self.patch_size,
                                                stride       = self.patch_size
                                                )

    def forward(self, x):
        return self.patch_projection(x).flatten(-2, -1).transpose(2,1)

if __name__ == "__main__":
    x = torch.rand(2, 3, 96, 96)
    pe = Patch_Embedding(image_size   = image_size, 
                        patch_size   = patch_size, 
                        num_channels = num_channels, 
                        d_model      = d_model)
    print(x.shape)
    print(pe(x).shape)