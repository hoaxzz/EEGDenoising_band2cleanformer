import torch
import torch.nn as nn

class LSTMBaseline(nn.Module):
    """
    Standard LSTM Baseline Model for 1D EEG Denoising.
    """
    def __init__(self, input_size=1, hidden_size=64, num_layers=2):
        super(LSTMBaseline, self).__init__()
        
        # LSTM Layer
        # input_size=1 because at each time step, we have 1 scalar value (amplitude)
        self.lstm = nn.LSTM(
            input_size=input_size, 
            hidden_size=hidden_size, 
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        
        # Fully connected layer to map LSTM outputs back to single feature
        # hidden_size * 2 because it's bidirectional
        self.fc = nn.Linear(hidden_size * 2, 1)
        
    def forward(self, x):
        # x expected shape: [Batch_size, Time_steps] or [Batch_size, Channels, Time_steps]
        # Reshape for LSTM: [Batch_size, Time_steps, Features]
        if x.dim() == 2:
            x = x.unsqueeze(2)
        elif x.dim() == 3:
            # If input is [Batch_size, Channels, Time_steps], swap to [Batch_size, Time_steps, Channels]
            x = x.transpose(1, 2)
            
        # lstm_out shape: [Batch_size, Time_steps, Hidden_size*2]
        lstm_out, _ = self.lstm(x)
        
        # Pass through linear layer: [Batch_size, Time_steps, 1]
        out = self.fc(lstm_out)
        
        return out.squeeze(2) # Back to [Batch_size, Time_steps]
