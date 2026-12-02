# -*- coding: utf-8 -*-
"""三个文本分类模型：TextCNN、BiLSTM-Attention、小型 Transformer。"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TextCNN(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        num_filters: int = 100,
        kernel_sizes: tuple[int, ...] = (2, 3, 4),
        dropout: float = 0.5,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList(
            [nn.Conv2d(1, num_filters, (k, embed_dim)) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)  # B, L, D
        emb = emb.unsqueeze(1)  # B, 1, L, D
        features = []
        for conv in self.convs:
            h = F.relu(conv(emb)).squeeze(3)  # B, F, L-k+1
            h = F.max_pool1d(h, h.size(2)).squeeze(2)
            features.append(h)
        h = torch.cat(features, dim=1)
        h = self.dropout(h)
        return self.fc(h)


class BiLSTMAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embed_dim: int = 128,
        hidden_size: int = 96,
        dropout: float = 0.4,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_size,
            batch_first=True,
            bidirectional=True,
            num_layers=1,
        )
        self.attn = nn.Linear(hidden_size * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != 0).unsqueeze(-1)  # B, L, 1
        emb = self.embedding(x)
        h, _ = self.lstm(emb)  # B, L, 2H
        scores = self.attn(h).squeeze(-1)  # B, L
        scores = scores.masked_fill(~mask.squeeze(-1), -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled = torch.bmm(weights.unsqueeze(1), h).squeeze(1)
        pooled = self.dropout(pooled)
        return self.fc(pooled)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1), :])


class TransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
        max_len: int = 64,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.pos = PositionalEncoding(d_model, max_len=max_len + 1, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)
        self.cls_id = 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls = torch.full((x.size(0), 1), self.cls_id, dtype=torch.long, device=x.device)
        x = torch.cat([cls, x], dim=1)
        pad_mask = x == 0  # CLS 不是 pad
        h = self.embedding(x)
        h = self.pos(h)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        h = self.norm(h[:, 0, :])
        h = self.dropout(h)
        return self.fc(h)


def build_model(name: str, vocab_size: int, num_classes: int, **kwargs) -> nn.Module:
    name = name.lower()
    if name == "textcnn":
        return TextCNN(vocab_size, num_classes, **kwargs)
    if name in {"bilstm", "bilstm_attn"}:
        return BiLSTMAttention(vocab_size, num_classes, **kwargs)
    if name in {"transformer", "transformer_encoder"}:
        return TransformerClassifier(vocab_size, num_classes, **kwargs)
    raise ValueError(f"unknown model: {name}")
