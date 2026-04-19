# dataset.py
# 定义 PyTorch 的 Dataset 接口，方便 DataLoader 进行批量加载。

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import config


class TranslationDataset(Dataset):
    """自定义数据集类，用于加载已编码好的 JSONL 文件"""

    def __init__(self, data_path):
        # 读取数据到内存
        self.data = pd.read_json(data_path, lines=True).to_dict(orient='records')

    def __len__(self):
        """返回数据集总大小"""
        return len(self.data)

    def __getitem__(self, index):
        """
        返回单个样本对。
        注意：这里的命名 src (source) 指源语言（中文），tgt (target) 指目标语言（英文）。
        """
        # 取出列表并转为 LongTensor (Embedding 层要求输入为 Long)
        src_tensor = torch.tensor(self.data[index]['zh'], dtype=torch.long)
        tgt_tensor = torch.tensor(self.data[index]['en'], dtype=torch.long)

        return src_tensor, tgt_tensor


def get_dataloader(train=True):
    """
    封装 DataLoader 的获取函数。
    :param train: True 返回训练集，False 返回测试集
    """
    filename = 'indexed_train.jsonl' if train else 'indexed_test.jsonl'
    dataset = TranslationDataset(config.PROCESSED_DATA_DIR / filename)

    # DataLoader 负责自动打包成 Batch 并打乱顺序
    return DataLoader(dataset, batch_size=config.BATCH_SIZE, shuffle=True)


if __name__ == '__main__':
    # 简单的测试代码，运行此文件可查看数据形状是否正确
    loader = get_dataloader()
    for src, tgt in loader:
        print(f"Source (zh) shape: {src.shape}")  # 应为 [Batch_Size, Seq_Len]
        print(f"Target (en) shape: {tgt.shape}")  # 应为 [Batch_Size, Seq_Len]
        break