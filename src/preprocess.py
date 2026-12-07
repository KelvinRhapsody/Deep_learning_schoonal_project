"""预处理层：中文分词、词表构建、序列化与数据增强。"""
from __future__ import annotations

import random
import sys

import jieba
import torch
from d2l import torch as d2l
from torch.utils.data import Dataset
from tqdm import tqdm


def build_vocab(text_list, max_vocab_size: int, min_freq: int = 2):
    """基于训练集统计词频构建词表，并截断到最大规模。"""
    all_tokens = []
    for text in tqdm(text_list, desc="分词并收集词元", file=sys.stdout):
        all_tokens.extend(list(jieba.lcut(str(text))))

    vocab = d2l.Vocab(all_tokens, min_freq=min_freq, reserved_tokens=["<pad>", "<unk>"])
    if len(vocab) > max_vocab_size:
        token_freqs = sorted(vocab.token_freqs, key=lambda x: x[1], reverse=True)
        keep = [t for t, _ in token_freqs[: max_vocab_size - 2]]
        vocab = d2l.Vocab(["<pad>", "<unk>"] + keep, min_freq=1,
                          reserved_tokens=["<pad>", "<unk>"])
    print(f"[预处理] 词表构建完成，有效词汇量: {len(vocab)}")
    return vocab


def text_to_seq(text: str, vocab, max_len: int):
    """文本 -> 定长索引序列（超长截断、不足补 padding）。"""
    words = list(jieba.lcut(str(text)))
    seq = vocab[words]
    if len(seq) > max_len:
        seq = seq[:max_len]
    else:
        seq += [vocab["<pad>"]] * (max_len - len(seq))
    return seq


def random_delete_aug(text: str, p: float = 0.3) -> str:
    """数据增强：以概率 p 随机删除一个非核心词。"""
    words = list(jieba.lcut(str(text)))
    if len(words) > 3 and random.random() < p:
        del words[random.randint(0, len(words) - 1)]
    return "".join(words)


class TextDataset(Dataset):
    """PyTorch 文本数据集，可选是否启用数据增强。"""

    def __init__(self, texts, labels, vocab, max_len: int, augment: bool = False):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_len = max_len
        self.augment = augment

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        if self.augment:
            text = random_delete_aug(text)
        seq = text_to_seq(text, self.vocab, self.max_len)
        return (
            torch.tensor(seq, dtype=torch.long),
            torch.tensor(self.labels[idx], dtype=torch.float),
        )
