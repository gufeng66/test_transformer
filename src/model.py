# model.py
import torch
from torch import nn
import config


class PositionEncoding(nn.Module):
    """
    位置编码模块。
    Transformer 本身不具备时序信息，需要通过位置编码告诉模型“哪个词在哪个位置”。
    这里使用论文中的 Sinusoidal 位置编码。
    """

    def __init__(self, d_model, max_len=5000):
        super().__init__()

        # 根据公式计算位置编码矩阵
        pe = torch.zeros(max_len, d_model)

        # pos: 表示词在句子中的绝对位置 (0, 1, 2, ...)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)

        # div_term: 计算分母部分 10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))

        # 偶数位置用 sin，奇数位置用 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 增加 batch 维度: (Max_Len, D_Model) -> (1, Max_Len, D_Model)
        pe = pe.unsqueeze(0)

        # 注册为 buffer: 这部分参数不需要反向传播更新，但保存模型时需要保存
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        :param x: 词嵌入向量 (Batch_Size, Seq_Len, D_Model)
        """
        # 将位置编码加到词嵌入上
        # 注意：只取前 Seq_Len 个位置的编码
        x = x + self.pe[:, :x.size(1), :].detach()  # detach 确保不计算梯度
        return x


class TranslationModel(nn.Module):
    def __init__(self, zh_vocab_size, en_vocab_size, zh_pad_idx, en_pad_idx):
        super().__init__()

        # 1. 嵌入层 (Embedding Layers)
        """
        self.src_embedding = nn.Embedding(中文词表大小, 向量维度, padding_idx=填充符)
        self.tgt_embedding = nn.Embedding(英文词表大小, 向量维度, padding_idx=填充符)
        """
        self.src_embedding = nn.Embedding(zh_vocab_size, config.DIM_MODEL, padding_idx=zh_pad_idx)
        self.tgt_embedding = nn.Embedding(en_vocab_size, config.DIM_MODEL, padding_idx=en_pad_idx)

        # 2. 位置编码
        self.position_encoding = PositionEncoding(d_model=config.DIM_MODEL)

        # 3. Transformer 核心模块
        # PyTorch 官方封装好的 Transformer，我们只需传入参数即可
        self.transformer = nn.Transformer(
            d_model=config.DIM_MODEL,# 向量维度
            nhead=config.NUM_HEADS,# 注意力头数（同时看4种关系）
            num_encoder_layers=config.NUM_ENCODER_LAYERS,# 编码器层数
            num_decoder_layers=config.NUM_DECODER_LAYERS,# 解码器层数
            batch_first=True  # 表示输入数据的形状是 (Batch, Seq, Feature) 而不是 (Seq, Batch),数据格式：[批次, 长度, 维度]
        )

        # 4. 输出层 (Generator)
        # 将 Transformer 输出的隐向量映射回目标语言的词表大小，做分类预测
        self.linear = nn.Linear(config.DIM_MODEL, en_vocab_size)

    def encode(self, src, src_mask):
        """
        编码器前向传播。提取中文意思 → 输出一个 “语义向量”
        :param src: 源语言索引 (Batch, Seq_Len)
        :param src_mask: 源语言 Padding Mask
        """
        # 步骤：Embedding -> Pos Encoding -> Encoder
        src_emb = self.src_embedding(src)# 中文 → 向量
        src_emb = self.position_encoding(src_emb)# 加位置

        # memory 是编码器的输出，也叫 "Context"，会传给解码器，memory = 中文的全部意思
        memory = self.transformer.encoder(src_emb, src_key_padding_mask=src_mask)
        return memory

    def decode(self, tgt, memory, tgt_mask, tgt_pad_mask, src_mask):
        """
        解码器前向传播。一个词一个词预测下一个词
        :param tgt: 目标语言索引 (Batch, Seq_Len)
        :param memory: 编码器的输出
        :param tgt_mask: 目标语言的 Mask (包含 Padding Mask 和 后续 Mask)
        :param src_mask: 源语言的 Padding Mask (用于 Encoder-Decoder Attention)
        """
        # 步骤：Embedding -> Pos Encoding -> Decoder
        tgt_emb = self.tgt_embedding(tgt)
        tgt_emb = self.position_encoding(tgt_emb)

        # 解码器生成
        output = self.transformer.decoder(
            tgt_emb,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_pad_mask,
            memory_key_padding_mask=src_mask
        )

        # 映射到词表
        return self.linear(output) # 转成单词概率

    def forward(self, src, tgt, src_pad_mask, tgt_pad_mask, tgt_mask):
        """
        整合编码和解码的完整流程，用于训练。
        """
        memory = self.encode(src, src_pad_mask)
        output = self.decode(tgt, memory, tgt_mask, tgt_pad_mask, src_pad_mask)
        return output