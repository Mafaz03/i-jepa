import torch
import matplotlib.pyplot as plt

class MLP(torch.nn.Module):
    def __init__(self, d_model: int, mlp_layers: int, expansion: int = 4):
        super().__init__()

        assert mlp_layers >= 1

        hidden_dim = d_model * expansion

        layers = []

        for i in range(mlp_layers):
            in_features = d_model if i == 0 else hidden_dim
            out_features = d_model if i == mlp_layers - 1 else hidden_dim

            layers.append(torch.nn.Linear(in_features, out_features))

            if i != mlp_layers - 1:
                layers.append(torch.nn.GELU())

        self.mlp = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)

class Encoder(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_layers: int, dropout: float = 0, expansion: int = 4):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.mlp_layers = mlp_layers
        self.dropout = dropout

        self.layer_norm1 = torch.nn.LayerNorm(self.d_model)
        self.self_attn = torch.nn.MultiheadAttention(embed_dim = self.d_model, 
                                                     num_heads = self.num_heads, 
                                                     dropout = self.dropout,
                                                     batch_first = True)
        
        self.layer_norm2 = torch.nn.LayerNorm(self.d_model)

        self.mlp = MLP(d_model = d_model, mlp_layers = mlp_layers, expansion = expansion)

    def forward(self, x):

        # First residual connection
        residual = x
        x = self.layer_norm1(x)
        attn_output, _ = self.self_attn(x, x, x)
        x = residual + attn_output

        # Second residual connection
        residual = x
        x = self.layer_norm2(x)
        mlp_output = self.mlp(x)
        x = residual + mlp_output

        return x
    

class Context_Encoder(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_layers: int, dropout: int = 0, num_blocks: int = 12, expansion: int = 4):
        super().__init__()

       
        layers = []

        for i in range(num_blocks):
            
            layers.append(Encoder(d_model    = d_model, 
                                  num_heads  = num_heads, 
                                  mlp_layers = mlp_layers, 
                                  dropout    = dropout,
                                  expansion  = expansion
                                  )
                        )
        self.blocks = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.blocks(x)

if __name__ == "__main__":
    x = torch.rand(2, 144, 384)

    context_encoder = Context_Encoder(d_model = 384, num_heads = 6, mlp_layers = 2, expansion = 4, dropout = 0, num_blocks = 12)
    print(context_encoder(x).shape)