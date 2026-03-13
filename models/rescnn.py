import torch
import torch.nn as nn


class MultiScaleResBlock(nn.Module):
    """
    Multi-scale residual block with parallel Conv1d branches.
    Three parallel branches with kernel sizes 3, 5, 7 capture
    features at different temporal scales, then concatenated + merged.
    A residual skip connection is added from block input to output.
    """
    def __init__(self, in_channels, out_channels):
        super(MultiScaleResBlock, self).__init__()

        branch_channels = out_channels // 3  # Each branch contributes 1/3 of channels

        # Branch 1: kernel=3
        self.branch3 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(branch_channels),
            nn.ReLU(),
        )
        # Branch 2: kernel=5
        self.branch5 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=5, padding=2),
            nn.BatchNorm1d(branch_channels),
            nn.ReLU(),
        )
        # Branch 3: kernel=7
        self.branch7 = nn.Sequential(
            nn.Conv1d(in_channels, branch_channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(branch_channels),
            nn.ReLU(),
        )

        # Merge concatenated branches back to out_channels
        merged_channels = branch_channels * 3
        self.merge = nn.Sequential(
            nn.Conv1d(merged_channels, out_channels, kernel_size=1),
            nn.BatchNorm1d(out_channels),
        )

        # Residual (identity or projection if channel dims differ)
        if in_channels != out_channels:
            self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.residual = nn.Identity()

        self.relu = nn.ReLU()

    def forward(self, x):
        identity = self.residual(x)

        # Parallel multi-scale branches
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        b7 = self.branch7(x)

        # Concatenate and merge
        out = torch.cat([b3, b5, b7], dim=1)
        out = self.merge(out)

        # Residual addition
        out = out + identity
        out = self.relu(out)
        return out


class ResCNNBaseline(nn.Module):
    """
    Multi-scale Residual CNN Baseline for EEG Denoising.
    Architecture as per Band2CleanFormer paper:
      - Initial Conv1d projection to 64 channels.
      - 3 stacked MultiScaleResBlocks (parallel kernels 3, 5, 7 + residual).
      - Final Conv1d(64, 1, kernel=1) reconstruction layer.
    Input: noisy EEG [Batch, Time]
    Output: denoised EEG [Batch, Time]
    """
    def __init__(self, in_channels=1, channels=64):
        super(ResCNNBaseline, self).__init__()

        # Input projection
        self.input_conv = nn.Sequential(
            nn.Conv1d(in_channels, channels, kernel_size=7, padding=3),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )

        # Multi-scale residual blocks
        self.resblock1 = MultiScaleResBlock(channels, channels)
        self.resblock2 = MultiScaleResBlock(channels, channels)
        self.resblock3 = MultiScaleResBlock(channels, channels)

        # Final reconstruction
        self.output_conv = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x):
        # x: [Batch, Time] or [Batch, Channels, Time]
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [Batch, 1, Time]

        x = self.input_conv(x)      # [Batch, channels, Time]
        x = self.resblock1(x)
        x = self.resblock2(x)
        x = self.resblock3(x)

        out = self.output_conv(x)   # [Batch, 1, Time]
        return out.squeeze(1)       # [Batch, Time]
