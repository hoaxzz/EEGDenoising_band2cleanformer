import torch
import torch.nn as nn
import torch.nn.functional as F

class CNNBaseline(nn.Module):
    """
    Standard CNN Baseline Model for 1D EEG Denoising.
    Takes noisy EEG as input and predicts clean EEG.
    """
    def __init__(self, in_channels=1, input_size=512, hidden_channels=32):
        super(CNNBaseline, self).__init__()
        
        # Encoder
        self.conv1 = nn.Conv1d(in_channels, hidden_channels, kernel_size=15, padding=7)
        self.conv2 = nn.Conv1d(hidden_channels, hidden_channels*2, kernel_size=15, padding=7)
        self.conv3 = nn.Conv1d(hidden_channels*2, hidden_channels*4, kernel_size=15, padding=7)
        
        # Decoder
        self.deconv1 = nn.ConvTranspose1d(hidden_channels*4, hidden_channels*2, kernel_size=15, padding=7)
        self.deconv2 = nn.ConvTranspose1d(hidden_channels*2, hidden_channels, kernel_size=15, padding=7)
        self.deconv3 = nn.ConvTranspose1d(hidden_channels, 1, kernel_size=15, padding=7)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # x expected shape: [Batch_size, Time_steps] or [Batch_size, Channels, Time_steps]
        # Reshape for Conv1d if 1D signal: [Batch_size, 1, Time_steps]
        if x.dim() == 2:
            x = x.unsqueeze(1)
            
        # Encoder
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        
        # Decoder
        x = self.relu(self.deconv1(x))
        x = self.relu(self.deconv2(x))
        
        # Output layer without activation (predicting clean signal)
        out = self.deconv3(x)
        
        return out.squeeze(1) # Back to [Batch_size, Time_steps]
