"""Compact Convolutional Transformer (Hassani & Khasahmadi, 2021).

Reference: https://github.com/SHI-Labs/Compact-Transformers (BSD-3).
"""

import torch
import torch.nn as nn


class ConvTokenizer(nn.Module):
    def __init__(self, dim=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, dim, 3, 1, 1),
        )

    def forward(self, x):
        return self.net(x)  # (B, dim, 8, 8)


class CCT(nn.Module):
    def __init__(
        self,
        dim=192,
        depth=7,
        heads=3,
        mlp_ratio=2.0,
        dropout=0.1,
        attn_dropout=0.1,
        num_classes=10,
    ):
        super().__init__()
        self.tokenizer = ConvTokenizer(dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 64 + 1, dim))  # CLS + tokens
        self.pos_drop = nn.Dropout(dropout)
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
        tokens = self.tokenizer(x).flatten(2).transpose(1, 2)  # (B, 64, dim)
        x = torch.cat([self.cls.expand(tokens.shape[0], -1, -1), tokens], dim=1)
        x = self.pos_drop(x + self.pos.expand(x.shape[0], -1, -1))
        x = self.encoder(x)
        return self.head(x[:, 0])
