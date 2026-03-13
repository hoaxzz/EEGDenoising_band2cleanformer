import torch
import torch.nn as nn


class CNNBaseline(nn.Module):
    """
    CNN Baseline Model for 1D EEG Denoising.
    Architecture as per Band2CleanFormer paper:
      4-layer 1D-CNN with 64 filters and kernel_size=3.
    Input: noisy EEG [Batch, Time]
    Output: denoised EEG [Batch, Time]
    """
    def __init__(self, in_channels=1, hidden_channels=64):
        super(CNNBaseline, self).__init__()

        self.encoder = nn.Sequential(
            # Layer 1
            nn.Conv1d(in_channels,      hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            # Layer 2
            nn.Conv1d(hidden_channels,  hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            # Layer 3
            nn.Conv1d(hidden_channels,  hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            # Layer 4
            nn.Conv1d(hidden_channels,  hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
        )

        # Output reconstruction layer (no activation — predicting clean signal)
        self.output_conv = nn.Conv1d(hidden_channels, 1, kernel_size=1)

    def forward(self, x):
        # x: [Batch, Time] or [Batch, Channels, Time]
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [Batch, 1, Time]

        x = self.encoder(x)          # [Batch, hidden_channels, Time]
        out = self.output_conv(x)    # [Batch, 1, Time]
        return out.squeeze(1)        # [Batch, Time]
