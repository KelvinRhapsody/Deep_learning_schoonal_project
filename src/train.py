"""训练层：单轮训练、验证循环与优化器工厂。"""
from __future__ import annotations

import sys

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm


def build_optimizer(name: str, params, lr: float):
    """构建优化器。"""
    name = name.lower()
    if name == "adam":
        return optim.Adam(params, lr=lr)
    if name == "adamw":
        return optim.AdamW(params, lr=lr)
    if name == "sgd":
        return optim.SGD(params, lr=lr, momentum=0.9)
    raise ValueError(f"未知优化器: {name}")


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """训练一个 epoch，返回平均损失与准确率。"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc="本轮训练", file=sys.stdout)
    for seq, label in pbar:
        seq, label = seq.to(device), label.to(device)
        optimizer.zero_grad()
        logits = model(seq)
        loss = loss_fn(logits, label)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = (torch.sigmoid(logits) > 0.5).float()
        correct += (pred == label).sum().item()
        total += label.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    """评估模型，返回损失、准确率与预测概率/真实标签。"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_prob, all_label = [], []
    pbar = tqdm(loader, desc="本轮验证", file=sys.stdout)
    for seq, label in pbar:
        seq, label = seq.to(device), label.to(device)
        logits = model(seq)
        loss = loss_fn(logits, label)
        total_loss += loss.item()

        prob = torch.sigmoid(logits)
        correct += ((prob > 0.5).float() == label).sum().item()
        total += label.size(0)
        all_prob.extend(prob.cpu().numpy())
        all_label.extend(label.cpu().numpy())
        pbar.set_postfix({"val_loss": f"{loss.item():.4f}"})
    return total_loss / len(loader), correct / total, all_prob, all_label


def fit(model, train_loader, val_loader, cfg, device, logger):
    """完整训练流程，返回历史曲线。"""
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(cfg["optimizer"], model.parameters(), cfg["lr"])
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(cfg["epochs"]):
        logger.info(f"----- 第 {epoch + 1}/{cfg['epochs']} 轮 -----")
        tr_loss, tr_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, loss_fn, device)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        logger.info(
            f"训练损失: {tr_loss:.4f} | 验证损失: {va_loss:.4f} | "
            f"训练精度: {tr_acc:.4f} | 验证精度: {va_acc:.4f}"
        )
    return history
