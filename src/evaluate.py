"""评估层：指标计算与结果可视化。"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, auc, confusion_matrix, f1_score, roc_curve,
)


def compute_metrics(y_true, y_prob) -> dict:
    """计算准确率、F1、AUC。"""
    y_pred = (np.asarray(y_prob) > 0.5).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "auc": float(auc(fpr, tpr)),
    }


def _save(fig, path, dpi):
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_curves(train_vals, val_vals, name: str, save_path: str, dpi: int = 150):
    """绘制训练/验证曲线。"""
    fig = plt.figure(figsize=(9, 5))
    plt.plot(train_vals, "-o", markersize=3, label=f"Train {name}")
    plt.plot(val_vals, "-s", markersize=3, label=f"Val {name}")
    plt.xlabel("Epoch")
    plt.ylabel(name)
    plt.title(f"{name} Curve")
    plt.grid(alpha=0.3)
    plt.legend()
    _save(fig, save_path, dpi)


def plot_confusion(y_true, y_prob, save_path: str, dpi: int = 150):
    """绘制混淆矩阵。"""
    y_pred = (np.asarray(y_prob) > 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig = plt.figure(figsize=(5, 4.5))
    plt.matshow(cm, cmap=plt.cm.Blues, fignum=fig.number)
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center",
                 color="white" if v > cm.max() / 2 else "black")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    _save(fig, save_path, dpi)


def plot_roc(y_true, y_prob, save_path: str, dpi: int = 150) -> float:
    """绘制 ROC 曲线，返回 AUC。"""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    fig = plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "r--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.grid(alpha=0.3)
    plt.legend(loc="lower right")
    _save(fig, save_path, dpi)
    return roc_auc


def dump_all(y_true, y_prob, history: dict, prefix: str, result_dir: str, dpi: int = 150):
    """一次性导出某模型的全部图表。"""
    os.makedirs(result_dir, exist_ok=True)
    plot_curves(history["train_loss"], history["val_loss"], "Loss",
                os.path.join(result_dir, f"{prefix}_loss.png"), dpi)
    plot_curves(history["train_acc"], history["val_acc"], "Acc",
                os.path.join(result_dir, f"{prefix}_acc.png"), dpi)
    plot_confusion(y_true, y_prob, os.path.join(result_dir, f"{prefix}_cm.png"), dpi)
    plot_roc(y_true, y_prob, os.path.join(result_dir, f"{prefix}_roc.png"), dpi)
