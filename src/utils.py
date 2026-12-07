"""通用工具：随机种子、设备选择、日志与计时。"""
from __future__ import annotations

import logging
import random
import time
from contextlib import contextmanager

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """固定所有随机源，保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(pref: str = "auto") -> torch.device:
    """根据配置选择运行设备。"""
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_logger(name: str = "textcls") -> logging.Logger:
    """获取统一格式的日志器。"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


@contextmanager
def timer(label: str, logger: logging.Logger | None = None):
    """上下文计时器。"""
    start = time.time()
    yield
    elapsed = time.time() - start
    msg = f"{label} 耗时 {elapsed:.2f}s"
    logger.info(msg) if logger else print(msg)
