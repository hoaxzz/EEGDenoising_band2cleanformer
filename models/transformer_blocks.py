import torch
import torch.nn as nn

class MultiHeadAttention(nn.Module):
    """
    Standard Multi-Head Attention block for Transformer.
    """
    def __init__(self, embed_dim, num_heads):
        super(MultiHeadAttention, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        
    def forward(self, q, k, v, mask=None):
        # We assume queries, keys, and values are of shape:
        # [Batch_size, Sequence_length, Embedding_dim]
        # output shape: [Batch_size, Sequence_length, Embedding_dim]
        attn_output, _ = self.attn(q, k, v, attn_mask=mask)
        return attn_output

class TransformerBlock(nn.Module):
    """
    A single layers of a standard Transformer Encoder.
    """
    def __init__(self, embed_dim, num_heads, ff_dim, dropout=0.1):
        super(TransformerBlock, self).__init__()
        
        self.attention = MultiHeadAttention(embed_dim, num_heads)
        self.norm1 = nn.LayerNorm(embed_dim)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim)
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # x expected shape: [Batch_size, Time_steps, Embedding_dim]
        
        # 1. Multi-head attention & Add & Norm
        attn_out = self.attention(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        
        # 2. Feed-forward network & Add & Norm
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        
        return x
