import torch
from predictor import *

class IJEPA_Model(torch.nn.Module):
    def __init__(self, d_model: int, context_num_heads: int, context_mlp_layers: int, context_expansion: int, context_dropout: int, context_num_blocks: int,
                 target_num_heads: int, target_mlp_layers: int, target_expansion: int, target_dropout: int, target_num_blocks: int,
                 height: int, width: int, image_size: int, patch_size: int, num_channels: int,
                 
                 predictor_num_heads: int, predictor_mlp_layers: int, predictor_expansion: int,
                 predictor_dropout: float, predictor_num_blocks: int, target_token_count: int):
        super().__init__()

        self.predictor_input = Predictor_Input(d_model            = d_model, 
                                               context_num_heads  = context_num_heads, 
                                               context_mlp_layers = context_mlp_layers, 
                                               context_expansion  = context_expansion, 
                                               context_dropout    = context_dropout, 
                                               context_num_blocks = context_num_blocks,
                                               target_num_heads   = target_num_heads, 
                                               target_mlp_layers  = target_mlp_layers, 
                                               target_expansion   = target_expansion, 
                                               target_dropout     = target_dropout,
                                               target_num_blocks  = target_num_blocks,
                                               height             = height, 
                                               width              = width, 
                                               image_size         = image_size, 
                                               patch_size         = patch_size, 
                                               num_channels       = num_channels)
        
        self.predictor = Predictor(d_model            = d_model, 
                                   num_heads          = predictor_num_heads, 
                                   mlp_layers         = predictor_mlp_layers, 
                                   expansion          = predictor_expansion, 
                                   dropout            = predictor_dropout,
                                   num_blocks         = predictor_num_blocks,
                                   target_token_count = target_token_count)

    def forward(self, x, context_indices, target_indices):
        # x: [B, 3, 96, 96]

        predictor_input, target_out = self.predictor_input(x, context_indices, target_indices)
        predicted_target = self.predictor(predictor_input)

        return predicted_target, target_out

