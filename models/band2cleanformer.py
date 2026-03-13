import torch
import torch.nn as nn
from models.transformer_blocks import TransformerBlock


class BandCNNEncoder(nn.Module):
    """
    Shared CNN encoder applied independently to each frequency band.
    Extracts local temporal features from a single-band EEG signal.
    Architecture as per Band2CleanFormer paper:
      - Conv1d(1,  64, kernel=7) + BN + ReLU
      - Conv1d(64, 64, kernel=5) + BN + ReLU
    Padding is set to keep the time dimension unchanged.
    """
    def __init__(self, out_channels=64):
        super(BandCNNEncoder, self).__init__()
        self.conv1 = nn.Conv1d(1, out_channels, kernel_size=7, padding=3)
        self.bn1   = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU()

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2)
        self.bn2   = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()

    def forward(self, x):
        # x: [Batch, 1, Time]
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.relu2(self.bn2(self.conv2(x)))
        return x  # [Batch, out_channels, Time]


class Band2CleanFormer(nn.Module):
    """
    Band2CleanFormer: Integrating band-specific processing and inter-band
    attention for robust EEG denoising.

    Pipeline (as per paper):
      1. Band decomposition (done externally; input is pre-decomposed).
      2. Shared CNN encoder applied per band → feature tensor per band.
      3. Inter-band Transformer: treats each band's pooled feature as a token
         so the model learns relationships ACROSS bands (inter-band attention).
      4. Broadcast inter-band context back to time dimension.
      5. CNN decoder reconstructs the clean EEG signal.

    Args:
        num_bands (int): Number of frequency bands (default=6).
        cnn_channels (int): Number of CNN feature channels (default=64).
        d_model (int): Transformer embedding dimension (default=64).
        num_heads (int): Number of attention heads (default=4).
        num_transformer_layers (int): Number of Transformer encoder layers (default=2).
        ff_dim (int): Feedforward dimension in Transformer (default=256).
    """
    def __init__(
        self,
        num_bands=6,
        cnn_channels=64,
        d_model=64,
        num_heads=4,
        num_transformer_layers=2,
        ff_dim=256
    ):
        super(Band2CleanFormer, self).__init__()

        self.num_bands   = num_bands
        self.cnn_channels = cnn_channels
        self.d_model     = d_model

        # ── 1. Shared CNN encoder (same weights applied to every band) ────────
        self.band_encoder = BandCNNEncoder(out_channels=cnn_channels)

        # ── 2. Projection: cnn_channels → d_model (for Transformer input) ────
        # Applied per time step after pooling the time dimension per band.
        self.band_proj = nn.Linear(cnn_channels, d_model)

        # ── 3. Inter-band Transformer Encoder ────────────────────────────────
        # Sequence length = num_bands (each band is one token)
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(embed_dim=d_model, num_heads=num_heads, ff_dim=ff_dim)
            for _ in range(num_transformer_layers)
        ])

        # ── 4. Context broadcast: project back to cnn_channels ───────────────
        self.context_proj = nn.Linear(d_model, cnn_channels)

        # ── 5. CNN Decoder ────────────────────────────────────────────────────
        # Operates on aggregated features after multiplying with inter-band context.
        # Conv1d(cnn_channels*num_bands, 64, kernel=3) → Conv1d(64, 1, kernel=1)
        self.decoder = nn.Sequential(
            nn.Conv1d(cnn_channels * num_bands, cnn_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(cnn_channels),
            nn.Conv1d(cnn_channels, 1, kernel_size=1)
        )

    def forward(self, multiband_x):
        """
        Args:
            multiband_x: [Batch, num_bands, Time] — pre-decomposed band signals.
        Returns:
            out: [Batch, Time] — denoised EEG signal.
        """
        B, num_bands, T = multiband_x.size()
        assert num_bands == self.num_bands, \
            f"Expected {self.num_bands} bands, got {num_bands}"

        # ── Step 1: Shared CNN encoder per band ──────────────────────────────
        # Process each band through the shared encoder independently.
        band_features = []
        for i in range(self.num_bands):
            band_i = multiband_x[:, i, :].unsqueeze(1)  # [B, 1, T]
            feat_i = self.band_encoder(band_i)           # [B, cnn_channels, T]
            band_features.append(feat_i)

        # ── Step 2: Build inter-band token sequence ───────────────────────────
        # Global average pool over time for each band → [B, num_bands, cnn_channels]
        band_pooled = torch.stack(
            [feat.mean(dim=-1) for feat in band_features], dim=1
        )  # [B, num_bands, cnn_channels]

        # Project to Transformer dimension
        band_tokens = self.band_proj(band_pooled)  # [B, num_bands, d_model]

        # ── Step 3: Inter-band Transformer ────────────────────────────────────
        x = band_tokens  # [B, num_bands, d_model]
        for block in self.transformer_blocks:
            x = block(x)   # [B, num_bands, d_model]

        # ── Step 4: Broadcast inter-band context back to time dimension ────────
        # context: [B, num_bands, cnn_channels] after projection
        context = self.context_proj(x)  # [B, num_bands, cnn_channels]

        # Scale each band's time-domain features by the learned inter-band context
        weighted_features = []
        for i in range(self.num_bands):
            scale = context[:, i, :].unsqueeze(-1)   # [B, cnn_channels, 1]
            weighted_features.append(band_features[i] * scale)  # [B, cnn_channels, T]

        # Concatenate all weighted band features along channel dim
        concat_features = torch.cat(weighted_features, dim=1)  # [B, cnn_channels*num_bands, T]

        # ── Step 5: CNN Decoder ───────────────────────────────────────────────
        out = self.decoder(concat_features)  # [B, 1, T]
        return out.squeeze(1)               # [B, T]
