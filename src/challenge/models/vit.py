"""Vision Transformer for CIFAR (patch 4), trained from scratch.

Reference: ViT (Dosovitskiy et al., 2021); small-size config follows https://github.com/omihub777/ViT-CIFAR (ViT-Ti style: dim 192, depth 12, 3 heads).
"""

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    def __init__(self, patch=4, dim=192):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)  # 32/4 -> 64 tokens

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, 64, dim)


class ViT(nn.Module):
    def __init__(
        self,
        dim=192,
        depth=12,
        heads=3,
        mlp_ratio=4.0,
        dropout=0.1,
        attn_dropout=0.0,
        num_classes=10,
    ):
        super().__init__()
        self.embed = PatchEmbed(4, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 64 + 1, dim))  # CLS + tokens
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=int(dim * mlp_ratio),
            dropout=attn_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, depth, norm=nn.LayerNorm(dim))
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.cls, std=0.02)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x):
        tokens = self.embed(x)
        x = torch.cat([self.cls.expand(tokens.shape[0], -1, -1), tokens], dim=1)
        x = self.drop(x + self.pos.expand(x.shape[0], -1, -1))
        x = self.encoder(x)
        return self.head(x[:, 0])
