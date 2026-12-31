import torch
from patch_embeddings import positional_encoding_2d, Sinusoidal_embedding, Patch_Embedding
from encoder import Context_Encoder, Encoder
from target_encoder import Target_Encoder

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

    def forward(self, context_indices: torch.Tensor, target_indices: torch.Tensor):

        context_pe = self.se.pe[context_indices]
        target_pe  = self.se.pe[target_indices]

        return context_pe, target_pe


class Predictor_Input(torch.nn.Module):
    def __init__(self, d_model: int, context_num_heads: int, context_mlp_layers: int, context_expansion: int, context_dropout: int, context_num_blocks: int,
                 target_num_heads: int, target_mlp_layers: int, target_expansion: int, target_dropout: int, target_num_blocks: int,
                 height: int, width: int, image_size: int, patch_size: int, num_channels: int):
        super().__init__()

        self.d_model = d_model

        self.patch_embedding = Patch_Embedding(image_size, patch_size, num_channels, d_model)

        self.context_encoder = Context_Encoder(d_model    = d_model, 
                                               num_heads  = context_num_heads, 
                                               mlp_layers = context_mlp_layers, 
                                               expansion  = context_expansion, 
                                               dropout    = context_dropout, 
                                               num_blocks = context_num_blocks)


        self.target_encoder = Target_Encoder(d_model    = d_model, 
                                             num_heads  = target_num_heads, 
                                             mlp_layers = target_mlp_layers, 
                                             expansion  = target_expansion, 
                                             dropout    = target_dropout, 
                                             num_blocks = target_num_blocks)


        
        self.positional_embedding_index_table = Positional_index(height, width, d_model)

        self.mask_token = Mask_Token(d_model)

    def forward(self, x, context_indices, target_indices):
        x = self.patch_embedding(x) # [B, N, d_model]

        context_patches = torch.gather(x, dim=1, index=context_indices.unsqueeze(-1).expand(-1, -1, self.d_model)) # [B, N_c, d_model]
        target_patches  = torch.gather(x, dim=1, index=target_indices.unsqueeze(-1).expand(-1, -1, self.d_model))  # [B, N_t d_model]
 
        context_pe, target_pe = self.positional_embedding_index_table(context_indices, target_indices) # [B, N_c d_model], [B, N_t d_model]

        context_branch = context_patches + context_pe       # [B, N_c, d_model]
        target_branch  = target_patches + target_pe         # [B, N_t d_model]et_encoder.update_target_encoder(context_encoder = self.context_encoder)

        context_out = self.context_encoder(context_branch)
        with torch.no_grad(): target_out  = self.target_encoder(target_branch)

        mask_tokens = self.mask_token(batch_size = x.shape[0], num_patches = target_indices.shape[1])  # [B, N_t, d_model]
        
        mask_tokens = mask_tokens + target_pe   # [B, N_t, d_model]
        context_out = context_out + context_pe  # [B, N_c, d_model]

        predictor_input = torch.cat((context_out, mask_tokens), dim=1)  # [B, N_c + N_t, d_model]


        return predictor_input, target_out



class Predictor(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_layers: int,
                 expansion: int, dropout: float, num_blocks: int, target_token_count: int):
        super().__init__()

        
        self.target_token_count = target_token_count
        self.d_model = d_model

        block_list = torch.nn.ModuleList()
        for _ in range(num_blocks):
            transfomer_block = Encoder(d_model, num_heads = num_heads, mlp_layers = mlp_layers,
                                                dropout = dropout, expansion = expansion)
            block_list.append(transfomer_block)

        self.blocks = torch.nn.Sequential(*block_list)

    def forward(self, x):
        return self.blocks(x)[:, -self.target_token_count:, :]
