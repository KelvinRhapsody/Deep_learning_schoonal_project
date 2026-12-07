"""单元测试：验证模型前向传播与预处理逻辑。"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import build_model


def test_lstm_forward():
    model = build_model("lstm", vocab_size=100, embed_dim=32, hidden_size=16, num_layers=1, dropout=0.1)
    x = torch.randint(0, 100, (8, 20))
    y = model(x)
    assert y.shape == (8,), y.shape


def test_resnet_forward():
    model = build_model("resnet", vocab_size=100, embed_dim=32, dropout=0.1)
    x = torch.randint(0, 100, (8, 20))
    y = model(x)
    assert y.shape == (8,), y.shape


if __name__ == "__main__":
    test_lstm_forward()
    test_resnet_forward()
    print("所有测试通过 ✔")
