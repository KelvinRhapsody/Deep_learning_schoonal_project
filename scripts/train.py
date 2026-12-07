"""训练入口：完整复现论文中的双模型对比实验。

用法:
    python scripts/train.py --config configs/config.yaml
    python scripts/train.py --config configs/config.yaml --force-download
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

# 允许以脚本方式直接运行
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data, evaluate, preprocess, train, utils
from src.models import build_model


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="中文情感文本分类训练")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = utils.get_logger("textcls")
    utils.set_seed(cfg["project"]["seed"])
    device = utils.resolve_device(cfg["train"].get("device", "auto"))
    logger.info(f"运行设备: {device}")

    # ---------- 1. 数据 ----------
    raw_path = os.path.join(cfg["data"]["raw_dir"], cfg["data"]["filename"])
    data.download_dataset(cfg["data"]["url"], raw_path, force=args.force_download)
    texts, labels = data.load_dataset(raw_path, cfg["data"]["text_col"], cfg["data"]["label_col"])
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te) = data.split_dataset(
        texts, labels, tuple(cfg["data"]["split"]), cfg["project"]["seed"]
    )

    # ---------- 2. 预处理 ----------
    vocab = preprocess.build_vocab(x_tr, cfg["data"]["vocab_size"], cfg["data"]["min_freq"])
    max_len = cfg["data"]["max_seq_len"]
    bs = cfg["train"]["batch_size"]
    train_loader = DataLoader(preprocess.TextDataset(x_tr, y_tr, vocab, max_len, augment=True),
                              batch_size=bs, shuffle=True)
    val_loader = DataLoader(preprocess.TextDataset(x_va, y_va, vocab, max_len),
                            batch_size=bs, shuffle=False)
    test_loader = DataLoader(preprocess.TextDataset(x_te, y_te, vocab, max_len),
                             batch_size=bs, shuffle=False)

    # ---------- 3. 双模型训练 + 评估 ----------
    result_dir = cfg["output"]["result_dir"]
    dpi = cfg["output"]["figure_dpi"]
    summary = {}

    for name, key in [("lstm", "LSTM"), ("resnet", "ResNet")]:
        logger.info("=" * 55)
        logger.info(f"开始训练【{key} 文本分类模型】")
        logger.info("=" * 55)
        model = build_model(
            name,
            vocab_size=len(vocab),
            embed_dim=cfg["model"]["embed_dim"],
            **(
                {"hidden_size": cfg["model"]["hidden_size"],
                 "num_layers": cfg["model"]["num_layers"],
                 "dropout": cfg["model"]["dropout"]}
                if name == "lstm"
                else {"dropout": cfg["model"]["dropout"]}
            ),
        ).to(device)

        hist = train.fit(model, train_loader, val_loader, cfg["train"], device, logger)
        _, acc, prob, label = train.evaluate(model, test_loader, torch.nn.BCEWithLogitsLoss(), device)
        metrics = evaluate.compute_metrics(label, prob)
        metrics["accuracy"] = acc
        evaluate.dump_all(label, prob, hist, name, result_dir, dpi)

        torch.save({"model_state": model.state_dict(), "vocab_tokens": vocab.token_freqs},
                   os.path.join(result_dir, f"{name}.pt"))
        summary[key] = metrics
        logger.info(f"[{key}] 准确率: {metrics['accuracy']:.4f} | "
                    f"F1: {metrics['f1']:.4f} | AUC: {metrics['auc']:.4f}")

    # ---------- 4. 汇总 ----------
    print("\n" + "=" * 60)
    print("                模型性能对比汇总")
    print("=" * 60)
    for k, m in summary.items():
        print(f"{k:7s} | 准确率: {m['accuracy']:.4f} | F1: {m['f1']:.4f} | AUC: {m['auc']:.4f}")
    print("=" * 60)
    with open(os.path.join(result_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"结果已保存至: {os.path.abspath(result_dir)}")


if __name__ == "__main__":
    main()
