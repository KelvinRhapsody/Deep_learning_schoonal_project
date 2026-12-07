"""模型层：LSTM 与一维 ResNet 两种文本分类网络。"""
from __future__ import annotations

import torch
import torch.nn as nn


class LSTMTextClassifier(nn.Module):
    """双向 LSTM 文本分类器。"""

    def __init__(self, vocab_size: int, embed_dim: int, hidden_size: int,
                 num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim, hidden_size, num_layers=num_layers,
            bidirectional=True, batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, 1)

    def forward(self, x):
        embed = self.embedding(x)
        out, _ = self.lstm(embed)
        out = self.dropout(out[:, -1, :])   # 取最后时刻隐状态
        return self.fc(out).squeeze(-1)


class ResBlock1D(nn.Module):
    """一维残差块。"""

    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_c, out_c, 3, stride, 1)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, 3, 1, 1)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = (
            nn.Sequential(nn.Conv1d(in_c, out_c, 1, stride), nn.BatchNorm1d(out_c))
            if stride != 1 or in_c != out_c else nn.Identity()
        )

    def forward(self, x):
        residual = self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + residual
        return self.relu(out)


class ResNetTextClassifier(nn.Module):
    """一维 ResNet 文本分类器。"""

    def __init__(self, vocab_size: int, embed_dim: int, dropout: float = 0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv1 = nn.Conv1d(embed_dim, 64, 3, 1, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.blocks = nn.Sequential(
            ResBlock1D(64, 64),
            ResBlock1D(64, 128, 2),
            ResBlock1D(128, 128),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, 1)

    def forward(self, x):
        embed = self.embedding(x).transpose(1, 2)   # (B, L, D) -> (B, D, L)
        out = self.relu(self.bn1(self.conv1(embed)))
        out = self.blocks(out)
        out = self.pool(out).squeeze(-1)
        return self.fc(self.dropout(out)).squeeze(-1)


MODEL_REGISTRY = {
    "lstm": LSTMTextClassifier,
    "resnet": ResNetTextClassifier,
}


def build_model(name: str, **kwargs) -> nn.Module:
    """按名称构建模型。"""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"未知模型: {name}，可选 {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
