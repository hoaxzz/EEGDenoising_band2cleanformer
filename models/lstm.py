import torch
import torch.nn as nn


class LSTMBaseline(nn.Module):
    """
    LSTM Baseline Model for 1D EEG Denoising.
    Architecture as per Band2CleanFormer paper:
      - 2-layer unidirectional LSTM with hidden_size=128.
    Input: noisy EEG [Batch, Time]
    Output: denoised EEG [Batch, Time]
    """
    def __init__(self, input_size=1, hidden_size=128, num_layers=2):
        super(LSTMBaseline, self).__init__()

        # Unidirectional LSTM (paper does NOT use bidirectional)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=False
        )

        # Map LSTM output to 1 value per time step
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: [Batch, Time] or [Batch, Channels, Time]
        if x.dim() == 2:
            x = x.unsqueeze(2)          # [Batch, Time, 1]
        elif x.dim() == 3:
            x = x.transpose(1, 2)      # [Batch, Time, Channels]

        # lstm_out: [Batch, Time, hidden_size]
        lstm_out, _ = self.lstm(x)

        # Map to 1 scalar per time step: [Batch, Time, 1]
        out = self.fc(lstm_out)

        return out.squeeze(2)           # [Batch, Time]
