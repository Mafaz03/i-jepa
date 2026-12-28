import torch
import matplotlib.pyplot as plt
import yaml
from pathlib import Path

config_path = Path(__file__).parent.parent / "configs" / "vit.yaml"

# with open(config_path, encoding="utf-8") as f:
#     config = yaml.safe_load(f) or {}

# d_model      = config['architecture']["small"]["d_model"]
# patch_size   = config['architecture']["small"]["patch_size"]
# num_channels = config['architecture']["small"]["num_channels"]
# image_size   = config['architecture']["small"]["image_size"]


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



def positional_encoding_2d(pe: torch.Tensor, height: int, width: int, d_model:int):
    assert d_model % 4 == 0, "d_model must be divisible by 4"

    
    half = d_model // 2

    div_term = 10000 ** (-2 * torch.arange(0, half, 2).float() / half)

    # Horizontal positions
    pos_w = torch.arange(width).float().unsqueeze(1)

    # Vertical positions
    pos_h = torch.arange(height).float().unsqueeze(1)

    # Horizontal sinusoidal encoding
    pe[0:half:2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).expand(-1, height, -1)
    pe[1:half:2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).expand(-1, height, -1)

    # Vertical sinusoidal encoding
    pe[half::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).expand(-1, -1, width)
    pe[half+1::2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).expand(-1, -1, width)

    # [D, H, W] -> [H, W, D] -> [H*W, D]
    pe = pe.permute(1, 2, 0).reshape(height * width, d_model)

    return pe

class Sinusoidal_embedding(torch.nn.Module):
    def __init__(self, height: int, width: int, d_model: int):
        super().__init__()

        assert d_model % 4 == 0, "d_model must be divisible by 4"

        self.height  = height
        self.width   = width
        self.d_model = d_model

        self.register_buffer("pe", torch.zeros(self.d_model, self.height, self.width, requires_grad=False))

    def forward(self, x):
        embedding = self.pe.permute(1, 2, 0).reshape(-1, self.d_model)
        return x + embedding.unsqueeze(0)   


if __name__ == "__main__":

    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    d_model      = config['architecture']["small"]["d_model"]
    patch_size   = config['architecture']["small"]["patch_size"]
    num_channels = config['architecture']["small"]["num_channels"]
    image_size   = config['architecture']["small"]["image_size"]

    grid_size = image_size // patch_size


    #### Patch embedding ####

    x = torch.rand(2, num_channels, image_size, image_size)


    pe = Patch_Embedding(image_size   = image_size, 
                        patch_size   = patch_size, 
                        num_channels = num_channels, 
                        d_model      = d_model)
    print(x.shape)
    pe_a = pe(x)
    print(f"Patch embedding shape (after): {pe_a.shape}")


    #### Sinusoidal embedding ####

    se_b = torch.randn(pe_a.shape)
    se_a = Sinusoidal_embedding(grid_size, grid_size, d_model).forward(se_b)

    print(f"Sinusoidal embedding shape (after): {se_a.shape}")


