import torch
from encoder import MLP, Encoder, Context_Encoder

class Target_Encoder(torch.nn.Module):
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

    def initialize_target_encoder(self, context_encoder):
        self.load_state_dict(context_encoder.state_dict())
        self.requires_grad_(False)
        self.eval()

    def update_target_encoder(self, context_encoder: torch.nn.Module, alpha: float = 0.96):
        assert context_encoder, "weights not valid"
        assert context_encoder.__class__.__name__.lower() == "context_encoder", f"Weights must be from a context encoder, got from {context_weights.__class__.__name__}"
        assert 0.0 <= alpha <= 1.0

        

    @torch.no_grad()
    def update_target_encoder(self, context_encoder, alpha: float = 0.996):

        assert 0.0 <= alpha <= 1.0

        target_params = dict(self.named_parameters())
        context_params = dict(context_encoder.named_parameters())

        assert target_params.keys() == context_params.keys()

        # EMA
        for name in target_params:
            target_params[name].copy_(alpha * target_params[name] + (1 - alpha) * context_params[name])

    def forward(self, x):
        return self.blocks(x)


if __name__ == "__main__":
    x = torch.rand(2, 144, 384)

    target_encoder  = Target_Encoder(d_model = 384, num_heads = 6, mlp_layers = 2, expansion = 4, dropout = 0, num_blocks = 12)
    context_encoder = Context_Encoder(d_model = 384, num_heads = 6, mlp_layers = 2, expansion = 4, dropout = 0, num_blocks = 12)


    # training ...
    target_encoder.initialize_target_encoder(context_encoder = context_encoder)
    target_encoder.update_target_encoder(context_encoder = context_encoder)
    print(target_encoder(x).shape)