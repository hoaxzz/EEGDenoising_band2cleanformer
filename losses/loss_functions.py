import torch
import torch.nn as nn

def get_loss_function(name="mse"):
    """
    Returns the appropriate PyTorch loss function based on the provided name.
    """
    if name.lower() == "mse":
        return nn.MSELoss()
    elif name.lower() == "mae" or name.lower() == "l1":
        return nn.L1Loss()
    else:
        raise ValueError(f"Unknown loss function {name}")

class RMSELoss(nn.Module):
    def __init__(self, eps=1e-8):
        super(RMSELoss, self).__init__()
        self.mse = nn.MSELoss()
        self.eps = eps
        
    def forward(self, y_pred, y_true):
        loss = torch.sqrt(self.mse(y_pred, y_true) + self.eps)
        return loss
