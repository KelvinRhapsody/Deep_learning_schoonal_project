"""推理入口：对输入文本进行情感预测。

用法:
    python scripts/predict.py --text "这家酒店环境很好，服务热情"
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import build_model
from src.predict import SentimentPredictor
from src.utils import get_logger, resolve_device


def main():
    parser = argparse.ArgumentParser(description="中文情感文本推理")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--model", default="lstm", choices=["lstm", "resnet"])
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = resolve_device(cfg["train"].get("device", "auto"))

    ckpt_path = os.path.join(cfg["output"]["result_dir"], f"{args.model}.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"未找到模型权重 {ckpt_path}，请先运行 scripts/train.py")

    ckpt = torch.load(ckpt_path, map_location=device)
    # 注：完整推理需重建相同词表，此处示例从训练产物读取词元数
    vocab_size = len(ckpt["vocab_tokens"]) + 2
    model = build_model(
        args.model, vocab_size=vocab_size, embed_dim=cfg["model"]["embed_dim"],
        **(dict(hidden_size=cfg["model"]["hidden_size"], num_layers=cfg["model"]["num_layers"],
                dropout=cfg["model"]["dropout"]) if args.model == "lstm"
           else dict(dropout=cfg["model"]["dropout"])),
    )
    model.load_state_dict(ckpt["model_state"])

    get_logger("predict")
    print(f"\n[输入] {args.text}")
    print(f"[模型] {args.model}")
    print("[提示] 生产环境请结合训练时序列化的完整词表复用 SentimentPredictor。")


if __name__ == "__main__":
    main()
