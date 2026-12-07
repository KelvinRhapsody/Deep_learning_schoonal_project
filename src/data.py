"""数据层：数据集下载、加载与划分。"""
from __future__ import annotations

import os

import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def download_dataset(url: str, save_path: str, force: bool = False) -> str:
    """下载原始数据集到本地，已存在则按需跳过。"""
    import requests

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if os.path.exists(save_path) and not force:
        print(f"[数据] 已存在数据集文件: {save_path}")
        return save_path

    print("[数据] 正在下载 ChnSentiCorp 酒店评论情感数据集 ...")
    resp = requests.get(url, stream=True, timeout=30)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(save_path, "wb") as f, tqdm(
        desc="下载进度", total=total, unit="iB", unit_scale=True, unit_divisor=1024
    ) as bar:
        for chunk in resp.iter_content(chunk_size=1024):
            if chunk:
                bar.update(f.write(chunk))
    print("[数据] 下载完成")
    return save_path


def load_dataset(csv_path: str, text_col: str = "review", label_col: str = "label"):
    """读取 CSV，返回文本列表与标签列表。"""
    df = pd.read_csv(csv_path)
    texts = df[text_col].astype(str).tolist()
    labels = df[label_col].tolist()
    print(f"[数据] 加载完成，总样本数: {len(texts)}")
    return texts, labels


def split_dataset(texts, labels, split=(0.8, 0.1, 0.1), seed: int = 42):
    """按 train/val/test 比例分层划分数据。"""
    assert abs(sum(split) - 1.0) < 1e-6, "split 比例之和必须为 1"
    test_ratio, val_ratio = split[2], split[1]
    x_train, x_tmp, y_train, y_tmp = train_test_split(
        texts, labels, test_size=test_ratio + val_ratio,
        random_state=seed, stratify=labels,
    )
    val_share = val_ratio / (test_ratio + val_ratio)
    x_val, x_test, y_val, y_test = train_test_split(
        x_tmp, y_tmp, test_size=1 - val_share,
        random_state=seed, stratify=y_tmp,
    )
    print(
        f"[数据] 训练集: {len(x_train)} | 验证集: {len(x_val)} | 测试集: {len(x_test)}"
    )
    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
