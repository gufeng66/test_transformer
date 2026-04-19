# train.py
# 包含训练循环、损失计算、优化器更新和模型保存。
import time
import torch
from torch.nn import CrossEntropyLoss
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import get_dataloader
from tokenizer import ChineseTokenizer, EnglishTokenizer
import config
from model import TranslationModel


def train_one_epoch(dataloader, model, loss_fn, optimizer, device):
    """训练一个 Epoch 的逻辑封装"""
    model.train()
    total_loss = 0

    for src, tgt in tqdm(dataloader, desc="训练中"):
        # 1. 数据移至 GPU/CPU
        src = src.to(device)
        tgt = tgt.to(device)

        # 2. 构建 Mask
        # Padding Mask: 告诉模型哪些位置是 <pad>，不需要关注
        src_pad_mask = (src == model.src_embedding.padding_idx).to(device)
        tgt_pad_mask = (tgt == model.tgt_embedding.padding_idx).to(device)

        # 3. 解码器输入与输出偏移
        # 训练时的技巧：Teacher Forcing
        # 解码器输入: <sos> I love you   (tgt[:, :-1] -> 去掉最后一个词)
        # 真实目标:   I love you <eos>   (tgt[:, 1:]  -> 去掉第一个词)
        tgt_input = tgt[:, :-1]
        tgt_out = tgt[:, 1:]

        # 生成 Subsequent Mask (Look-ahead Mask): 防止解码器看到未来的词
        tgt_mask = model.transformer.generate_square_subsequent_mask(tgt_input.size(1)).to(device)

        # 4. 前向传播
        optimizer.zero_grad()  # 清空上一轮的梯度
        output = model(src, tgt_input, src_pad_mask, tgt_pad_mask[:, :-1], tgt_mask)

        # 5. 计算损失
        # output shape: [Batch, Seq-1, Vocab_Size]
        # tgt_out shape: [Batch, Seq-1]
        # 需要把 output 展平成 [Batch*(Seq-1), Vocab_Size]
        # 把 tgt_out 展平成 [Batch*(Seq-1)]
        loss = loss_fn(output.reshape(-1, output.shape[-1]), tgt_out.reshape(-1))

        # 6. 反向传播与优化
        loss.backward()  # 计算梯度
        optimizer.step()  # 更新参数

        total_loss += loss.item()

    return total_loss / len(dataloader)


def train():
    # 0. 准备工作
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # 1. 加载数据
    dataloader = get_dataloader(train=True)

    # 2. 加载 Tokenizer (为了获取 vocab_size 和 pad_idx)
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')

    # 3. 初始化模型
    model = TranslationModel(
        zh_vocab_size=zh_tokenizer.vocab_size,
        en_vocab_size=en_tokenizer.vocab_size,
        zh_pad_idx=zh_tokenizer.pad_idx,
        en_pad_idx=en_tokenizer.pad_idx
    ).to(device)

    # 4. 定义损失函数和优化器
    # ignore_index: 计算损失时忽略 <pad> 标记，因为填充部分不应该影响梯度
    loss_fn = CrossEntropyLoss(ignore_index=en_tokenizer.pad_idx)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # 5. TensorBoard 可视化 (可选)
    writer = SummaryWriter(log_dir=config.LOGS_DIR / time.strftime('%Y-%m-%d_%H-%M-%S'))

    best_loss = float('inf')

    # 6. 开始训练循环
    print(f"开始训练，共 {config.EPOCHS} 轮...")
    for epoch in range(config.EPOCHS):
        print(f"\nEpoch {epoch + 1}/{config.EPOCHS}")

        avg_loss = train_one_epoch(dataloader, model, loss_fn, optimizer, device)

        print(f"平均 Loss: {avg_loss:.4f}")
        writer.add_scalar('Loss/train', avg_loss, epoch)

        # 7. 保存最佳模型
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), config.MODELS_DIR / 'model.pt')
            print("-> 最佳模型已保存")

    print("训练完成！")


if __name__ == '__main__':
    train()