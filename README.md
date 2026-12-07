<div align="center">

# 🧠 Chinese Sentiment Text Classification

**LSTM vs. 1D-ResNet · PyTorch 深度学习文本分类工程**

基于 PyTorch 的中文酒店评论情感二分类项目，完整落地「数据 → 预处理 → 建模 → 训练 → 评估 → 可视化」全流程，
并对 **双向 LSTM** 与 **一维 ResNet** 两套网络进行控制变量对比实验。

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Production--Ready-brightgreen)

</div>

---

## 📖 目录

- [项目简介](#-项目简介)
- [核心特性](#-核心特性)
- [实验结果](#-实验结果)
- [项目结构](#-项目结构)
- [快速开始](#-快速开始)
- [配置说明](#-配置说明)
- [数据说明](#-数据说明)
- [模型架构](#-模型架构)
- [可视化示例](#-可视化示例)
- [技术栈](#-技术栈)
- [可复现性](#-可复现性)
- [Roadmap](#-roadmap)
- [License](#-license)

---

## 🎯 项目简介

文本情感分类是 NLP 的基础任务之一，广泛用于电商评价、舆情监测与服务评价场景。中文文本无天然分词间隔、
语义依赖上下文，传统规则方法效果有限，因此本项目采用深度学习端到端建模：

> **输入** 中文评论文本 → **输出** 情感极性（`1` = 正面，`0` = 负面）

项目在统一数据与配置下训练 **双向 LSTM** 与 **一维 ResNet** 两套模型，从准确率、F1、AUC 三个维度做对比，
并输出损失/精度曲线、混淆矩阵与 ROC 曲线，形成一套可复现、可扩展的深度学习分类基线。

---

## ✨ 核心特性

| 能力 | 说明 |
| --- | --- |
| 🧩 **工程化代码结构** | `src/` 分层（data / preprocess / models / train / evaluate / predict），高内聚低耦合 |
| ⚙️ **配置驱动** | 一切实验参数集中于 `configs/config.yaml`，无需改代码即可切换模型与超参 |
| 🔁 **可复现实验** | 全局随机种子固定、分层抽样划分、结果落盘 `summary.json` |
| 🀄 **中文 NLP 预处理** | jieba 分词、词表截断、序列定长、随机删词增强 |
| 🏗️ **双模型对比** | LSTM 与一维 ResNet 共用训练/评估管线，公平对比 |
| 📊 **多维评估可视化** | 损失/精度曲线、混淆矩阵、ROC-AUC 一键导出 |
| 🧪 **单元测试** | 模型前向传播测试，保障结构正确性 |

---

## 📈 实验结果

在 ChnSentiCorp 酒店评论数据集（约 7,766 条），8:1:1 划分，第 2 组超参（`lr=5e-4, bs=32, dropout=0.2, Adam`）下：

| 模型 | 准确率 (Accuracy) | F1 分数 | AUC |
| :--- | :---: | :---: | :---: |
| **LSTM (BiLSTM)** | **0.8250** | **0.8755** | 0.8887 |
| **1D ResNet** | 0.8108 | 0.8738 | **0.8899** |

> **结论**：中文文本属于典型时序数据，LSTM 依靠门控结构更擅长捕捉上下文依赖，综合指标略优；
> 一维 ResNet 侧重局部特征，AUC 表现相当。两套模型均具备良好的判别能力。

---

## 🗂 项目结构

```text
deep_learning_text_classify/
├── configs/
│   └── config.yaml              # 全局实验配置（数据 / 模型 / 训练 / 输出）
├── data/
│   └── raw/                     # 原始数据集（自动下载，已 gitignore）
├── src/                         # 核心源码包
│   ├── data.py                  # 数据下载、加载、划分
│   ├── preprocess.py            # 分词、词表、序列化、数据增强
│   ├── models.py                # LSTM / 一维 ResNet 模型定义
│   ├── train.py                 # 训练与验证循环
│   ├── evaluate.py              # 指标计算与可视化
│   ├── predict.py               # 推理封装
│   └── utils.py                 # 种子、设备、日志、计时
├── scripts/
│   ├── train.py                 # 🚀 训练入口
│   └── predict.py               # 推理入口
├── notebooks/
│   └── exploration.ipynb        # 原始探索性 Notebook（保留实验过程）
├── tests/
│   └── test_models.py           # 模型结构单元测试
├── results/                     # 训练产物与可视化图表
├── requirements.txt
└── README.md
```

---

## 🚀 快速开始

### 1. 环境准备

```bash
# 建议使用虚拟环境
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. 训练模型

```bash
# 自动下载数据集并完成双模型训练 + 评估 + 绘图
python scripts/train.py --config configs/config.yaml
```

> 首次运行会自动下载 ChnSentiCorp 数据集到 `data/raw/`；如需强制重新下载，加 `--force-download`。

训练结束后：

- 模型权重与指标保存至 `results/`（`lstm.pt` / `resnet.pt` / `summary.json`）
- 全部图表保存至 `results/`

### 3. 运行测试

```bash
python tests/test_models.py
```

---

## ⚙️ 配置说明

`configs/config.yaml` 主要字段：

| 分组 | 关键项 | 说明 |
| --- | --- | --- |
| `data` | `split`, `max_seq_len`, `vocab_size` | 数据划分比例、序列长度、词表上限 |
| `model` | `embed_dim`, `hidden_size`, `dropout` | 词向量维度、LSTM 隐层、Dropout |
| `train` | `epochs`, `batch_size`, `lr`, `optimizer` | 训练轮次、批大小、学习率、优化器 |
| `search_grid` | 4 组超参 | 课程要求的超参数调优网格 |
| `output` | `result_dir`, `figure_dpi` | 输出目录与图表分辨率 |

---

## 📚 数据说明

- **数据集**：[ChnSentiCorp 酒店评论情感数据集](https://github.com/SophonPlus/ChineseNlpCorpus)
- **规模**：约 7,766 条中文评论，正负样本相对均衡
- **标签**：`0` = 负面，`1` = 正面
- **授权**：公开学术数据集，仅用于学习研究

---

## 🏗 模型架构

**① 双向 LSTM**
```text
Embedding(256) → BiLSTM(128×2, 2 layers) → Dropout → Linear(256→1) → Sigmoid
```

**② 一维 ResNet**
```text
Embedding(256) → Conv1d+BN+ReLU → [ResBlock1D ×3] → GlobalAvgPool → Dropout → Linear(128→1) → Sigmoid
```

---

## 📊 可视化示例

训练过程会自动生成以下图表（见 `results/`）：

| LSTM 损失曲线 | LSTM 混淆矩阵 | LSTM ROC |
| :---:|:---:|:---:|
| ![lstm_loss](results/lstm_loss.png) | ![lstm_cm](results/lstm_cm.png) | ![lstm_roc](results/lstm_roc.png) |

| ResNet 损失曲线 | ResNet 混淆矩阵 | ResNet ROC |
| :---:|:---:|:---:|
| ![res_loss](results/res_loss.png) | ![res_cm](results/res_cm.png) | ![res_roc](results/res_roc.png) |

---

## 🛠 技术栈

| 层次 | 技术 |
| --- | --- |
| 深度学习 | PyTorch、d2l |
| 中文分词 | jieba |
| 数据处理 | NumPy、Pandas、scikit-learn |
| 可视化 | Matplotlib |
| 工程化 | PyYAML、模块化源码、单元测试、日志 |

---

## 🔬 可复现性

- 全局种子 `seed=42`（`utils.set_seed`）
- 分层抽样划分，保证训练/验证/测试正负比例一致
- 超参、模型结构完全由配置文件控制
- 评估指标与图表自动落盘，便于横向对比

---

## 🗺 Roadmap

- [ ] 引入预训练词向量 / BERT 等预训练语言模型
- [ ] 丰富数据增强（同义替换、回译、语序扰动）
- [ ] 拓展至多分类 / 多标签文本任务
- [ ] 提供 FastAPI/Flask 在线推理服务与前端演示

---

## 📄 License

本项目基于 [MIT License](LICENSE) 开源，仅用于学习与研究目的。

<div align="center">

**⭐ 如果这个项目对你有帮助，欢迎 Star！**

</div>
