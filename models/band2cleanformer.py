import torch
import torch.nn as nn
from models.transformer_blocks import TransformerBlock

class CNNFeatureExtractor(nn.Module):
    """
    CNN module to extract local features from a 1D sequence.
    Can be applied to single or multi-band EEG inputs.
    """
    def __init__(self, in_channels, out_channels):
        super(CNNFeatureExtractor, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels // 2, kernel_size=15, padding=7)
        self.relu1 = nn.ReLU()
        self.bn1 = nn.BatchNorm1d(out_channels // 2)
        
        self.conv2 = nn.Conv1d(out_channels // 2, out_channels, kernel_size=15, padding=7)
        self.relu2 = nn.ReLU()
        self.bn2 = nn.BatchNorm1d(out_channels)
        
    def forward(self, x):
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        return x

class MultiBandFusion(nn.Module):
    """
    Fuses multiple frequency bands into a single representation.
    """
    def __init__(self, num_bands, feature_dim):
        super(MultiBandFusion, self).__init__()
        # We assume each band has `feature_dim` channels after individual CNN extraction,
        # or we just fuse them directly if they are raw.
        # Here, we do a 1x1 conv to fuse the channel dimension
        self.fusion_conv = nn.Conv1d(num_bands * feature_dim, feature_dim, kernel_size=1)
        self.relu = nn.ReLU()
        
    def forward(self, x_list):
        # x_list is a list of tensors of shape [Batch, Channels, Time]
        # Concatenate along the channel dimension
        x_concat = torch.cat(x_list, dim=1)
        # Fuse
        x_fused = self.relu(self.fusion_conv(x_concat))
        return x_fused

class Band2CleanFormer(nn.Module):
    """
    Main model for EEG Denoising based on the Band2CleanFormer architecture.
    It takes multi-band EEG signals as input, uses CNN for local feature extraction,
    Transformers for global sequence modeling, and outputs the clean EEG signal.
    """
    def __init__(self, num_bands=6, cnn_channels=32, d_model=64, num_heads=4, num_transformer_layers=2, ff_dim=128):
        super(Band2CleanFormer, self).__init__()
        
        self.num_bands = num_bands
        self.d_model = d_model
        
        # 1. Feature Extraction per band (optional optimization: share weights or independent)
        # Here we use independent extractors for each band
        self.band_extractors = nn.ModuleList([
            CNNFeatureExtractor(in_channels=1, out_channels=cnn_channels) for _ in range(num_bands)
        ])
        
        # 2. Multi-band Fusion
        self.fusion = MultiBandFusion(num_bands=num_bands, feature_dim=cnn_channels)
        
        # 3. Projection to Transformer dimension
        self.proj_to_transformer = nn.Conv1d(cnn_channels, d_model, kernel_size=1)
        
        # Positional Encoding (learnable or fixed; here we use an embedding if sequence is fixed length,
        # or just a simplified learnable parameter for max length, say 1024)
        self.max_len = 2048
        self.position_embedding = nn.Embedding(self.max_len, d_model)
        
        # 4. Transformer Encoder
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embed_dim=d_model, num_heads=num_heads, ff_dim=ff_dim)
            for _ in range(num_transformer_layers)
        ])
        
        # 5. Output Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(d_model, cnn_channels, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.BatchNorm1d(cnn_channels),
            nn.ConvTranspose1d(cnn_channels, 1, kernel_size=15, padding=7)
        )
        
    def forward(self, multiband_x):
        # multiband_x expected shape: [Batch_size, Num_Bands, Time_steps]
        batch_size, num_bands, time_steps = multiband_x.size()
        
        assert num_bands == self.num_bands, f"Expected {self.num_bands} bands, but got {num_bands}"
        
        # 1. Feature Extraction
        band_features = []
        for i in range(self.num_bands):
            # Extract i-th band: shape [Batch, 1, Time]
            band_i = multiband_x[:, i, :].unsqueeze(1)
            # Apply feature extractor: output shape [Batch, Channels, Time]
            feat_i = self.band_extractors[i](band_i)
            band_features.append(feat_i)
            
        # 2. Fusion: [Batch, Channels, Time]
        fused_features = self.fusion(band_features)
        
        # 3. Projection: [Batch, d_model, Time]
        x = self.proj_to_transformer(fused_features)
        
        # Reshape for transformer: [Batch, Time, d_model]
        x = x.permute(0, 2, 1)
        
        # Add positional embedding
        positions = torch.arange(0, time_steps, device=x.device).unsqueeze(0).expand(batch_size, time_steps)
        # Ensure we don't exceed max_len
        positions = torch.clamp(positions, max=self.max_len - 1)
        x = x + self.position_embedding(positions)
        
        # 4. Transformer Blocks
        for block in self.transformer_blocks:
            x = block(x)
            
        # 5. Decoder
        # Reshape back to [Batch, d_model, Time]
        x = x.permute(0, 2, 1)
        out = self.decoder(x)
        
        # Remove channel dim: [Batch, Time]
        return out.squeeze(1)
