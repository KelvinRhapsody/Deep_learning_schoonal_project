"""推理层：加载已训练模型对新文本进行情感预测。"""
from __future__ import annotations

import torch

from .preprocess import text_to_seq


class SentimentPredictor:
    """封装模型、词表与配置的推理器。"""

    def __init__(self, model, vocab, max_len: int, device: torch.device):
        self.model = model.to(device).eval()
        self.vocab = vocab
        self.max_len = max_len
        self.device = device

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        seq = text_to_seq(text, self.vocab, self.max_len)
        x = torch.tensor([seq], dtype=torch.long, device=self.device)
        prob = torch.sigmoid(self.model(x)).item()
        label = 1 if prob > 0.5 else 0
        return {
            "text": text,
            "label": label,
            "sentiment": "正面" if label == 1 else "负面",
            "confidence": prob if label == 1 else 1 - prob,
        }
