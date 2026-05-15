# Transformer 中英翻译项目

这是一个基于 PyTorch `nn.Transformer` 实现的中文到英文机器翻译项目。项目从中英平行语料 `cmn.txt` 出发，完成数据清洗、词表构建、文本编码、模型训练、BLEU 评估和交互式翻译推理。

## 项目功能

- 使用中文字符级分词、英文 NLTK 单词级分词。
- 自动构建中文和英文词表。
- 将原始平行语料转换为固定长度的索引序列。
- 使用 Encoder-Decoder Transformer 训练中文到英文翻译模型。
- 支持 TensorBoard 查看训练损失。
- 支持 BLEU-4 指标评估。
- 支持命令行交互式翻译。

## 目录结构

```text
transformer/
├── data/
│   ├── raw/
│   │   └── cmn.txt                  # 原始中英平行语料
│   └── processed/                   # 预处理后的词表和索引数据
│       ├── zh_vocab.txt
│       ├── en_vocab.txt
│       ├── indexed_train.jsonl
│       └── indexed_test.jsonl
├── logs/                            # TensorBoard 训练日志
├── models/
│   └── model.pt                     # 训练得到的模型权重
├── src/
│   ├── config.py                    # 路径和超参数配置
│   ├── tokenizer.py                 # 中文/英文分词器与词表工具
│   ├── process.py                   # 数据预处理脚本
│   ├── dataset.py                   # PyTorch Dataset/DataLoader
│   ├── model.py                     # Transformer 翻译模型
│   ├── train.py                     # 训练入口
│   ├── evaluate.py                  # BLEU 评估入口
│   └── predict.py                   # 交互式翻译入口
└── test/                            # 测试数据和实验文件
```

## 环境要求

建议使用 Python 3.10 或更高版本。

主要依赖：

- `torch`
- `pandas`
- `scikit-learn`
- `nltk`
- `tqdm`
- `tensorboard`

安装依赖：

```bash
pip install torch pandas scikit-learn nltk tqdm tensorboard
```

如果需要使用 GPU，请根据自己的 CUDA 版本到 PyTorch 官网选择对应的安装命令。

首次运行前，建议下载 NLTK 英文分词资源：

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

## 数据准备

原始语料文件放在：

```text
data/raw/cmn.txt
```

代码默认读取前两列：

```text
英文句子<TAB>中文句子
```

预处理脚本会完成以下操作：

1. 读取原始语料。
2. 删除空值和空白文本。
3. 按 8:2 划分训练集和测试集。
4. 基于训练集构建中英文词表。
5. 将文本编码为固定长度索引序列。
6. 保存到 `data/processed/`。

运行预处理：

```bash
python src/process.py
```

## 训练模型

训练前请确保已经运行过数据预处理，并且 `data/processed/` 下存在词表和索引数据。

```bash
python src/train.py
```

训练过程中会：

- 自动选择 `cuda` 或 `cpu`。
- 使用交叉熵损失训练模型。
- 将最佳模型保存到 `models/model.pt`。
- 将训练日志写入 `logs/`。

默认训练配置位于 `src/config.py`：

```python
DIM_MODEL = 128
NUM_HEADS = 4
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2
BATCH_SIZE = 128
SEQ_LEN = 30
LEARNING_RATE = 1e-3
EPOCHS = 30
```

可以根据显存、数据量和训练效果调整这些参数。

## 查看训练日志

训练后可以使用 TensorBoard 查看 Loss 曲线：

```bash
tensorboard --logdir logs
```

然后在浏览器打开终端提示的地址，通常是：

```text
http://localhost:6006
```

## 模型评估

评估脚本会在测试集上生成翻译结果，并计算 BLEU-4 分数。

运行评估：

```bash
python src/evaluate.py
```

注意：当前评估实现为了复用推理函数，会逐条样本生成翻译，速度相对较慢。

## 交互式翻译

确保以下文件已经存在：

- `data/processed/zh_vocab.txt`
- `data/processed/en_vocab.txt`
- `models/model.pt`

启动翻译：

```bash
python src/predict.py
```

输入中文句子后，程序会输出英文翻译结果。输入 `quit` 退出。

示例：

```text
请输入中文: 我爱你
翻译结果: i love you
```

## 运行流程建议

首次完整运行推荐按以下顺序执行：

```bash
python src/process.py
python src/train.py
python src/evaluate.py
python src/predict.py
```

如果仓库中已经包含 `data/processed/` 和 `models/model.pt`，可以直接运行：

```bash
python src/predict.py
```

## 常见问题

### 1. NLTK 提示缺少 `punkt` 或 `punkt_tab`

运行：

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

### 2. 找不到 `models/model.pt`

说明还没有训练并保存模型。请先运行：

```bash
python src/train.py
```

### 3. 找不到词表文件

说明还没有执行数据预处理。请先运行：

```bash
python src/process.py
```

### 4. 训练速度较慢

可以尝试：

- 使用支持 CUDA 的 GPU 环境。
- 减小 `BATCH_SIZE` 或 `EPOCHS`。
- 减小 `DIM_MODEL`、Encoder/Decoder 层数。
- 缩短 `SEQ_LEN`。

## 说明

本项目适合作为 Transformer 机器翻译入门示例，代码结构清晰，便于学习数据预处理、分词、词表构建、Encoder-Decoder 结构、Teacher Forcing、自回归解码和 BLEU 评估等核心流程。
