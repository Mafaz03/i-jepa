import torch

class IJEPA_Loss(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.loss_fn = torch.nn.MSELoss()

    def forward(self, predicted_target, target_out):
        assert predicted_target.shape == target_out.shape, f"Make sure {predicted_target.shape} and {target_out.shape} are same"

        target_out = target_out.detach()
        
        return self.loss_fn(predicted_target, target_out)