import torch
import torch.nn as nn
import torch.nn.functional as F

class ResidualBlock(nn.Module):
    """
    1D Residual Block for ResCNN.
    """
    def __init__(self, in_channels, out_channels, kernel_size=15, padding=7):
        super(ResidualBlock, self).__init__()
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        # If input and output channels differ, use a 1x1 conv to match dimensions
        if in_channels != out_channels:
            self.identity_mapping = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.identity_mapping = nn.Identity()
            
    def forward(self, x):
        identity = self.identity_mapping(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity
        out = self.relu(out)
        
        return out

class ResCNNBaseline(nn.Module):
    """
    Residual CNN Baseline Model.
    """
    def __init__(self, in_channels=1, channels=32):
        super(ResCNNBaseline, self).__init__()
        
        # Initial Convolution
        self.initial_conv = nn.Conv1d(in_channels, channels, kernel_size=15, padding=7)
        self.relu = nn.ReLU()
        
        # Residual Blocks
        self.resblock1 = ResidualBlock(channels, channels)
        self.resblock2 = ResidualBlock(channels, channels*2)
        self.resblock3 = ResidualBlock(channels*2, channels)
        
        # Final reconstruction layer
        self.final_conv = nn.Conv1d(channels, 1, kernel_size=15, padding=7)
        
    def forward(self, x):
        # x expected shape: [Batch_size, Time_steps] or [Batch_size, Channels, Time_steps]
        if x.dim() == 2:
            x = x.unsqueeze(1) # [Batch_size, 1, Time_steps]
            
        x = self.relu(self.initial_conv(x))
        
        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.resblock3(x)
        
        out = self.final_conv(x)
        
        return out.squeeze(1) # [Batch_size, Time_steps]
