# config.py
from pathlib import Path

# ---------------------- 路径配置 ----------------------
# 获取项目根目录（即 config.py 所在目录的父级）
BASE_DIR = Path(__file__).parent.parent

# 定义各数据/文件存放路径
MODELS_DIR = BASE_DIR / 'models'          # 训练好的模型保存位置
PROCESSED_DATA_DIR = BASE_DIR / 'data' / 'processed'  # 处理后的数据
RAW_DATA_DIR = BASE_DIR / 'data' / 'raw'  # 原始数据（如 cmn.txt）
LOGS_DIR = BASE_DIR / 'logs'                # TensorBoard 日志

# ---------------------- 模型超参数 ----------------------
DIM_MODEL = 128          # 词向量维度 (Embedding Size)，也是 Transformer 内部特征维度
NUM_HEADS = 4             # 多头注意力 (Multi-Head Attention) 的头数
NUM_ENCODER_LAYERS = 2    # 编码器 (Encoder) 的层数
NUM_DECODER_LAYERS = 2    # 解码器 (Decoder) 的层数

# ---------------------- 训练超参数 ----------------------
BATCH_SIZE = 128          # 批次大小：一次参数更新所使用的样本数
SEQ_LEN = 30               # 最大序列长度：输入/输出句子的最大单词数
LEARNING_RATE = 1e-3       # 学习率
EPOCHS = 30                # 训练轮数