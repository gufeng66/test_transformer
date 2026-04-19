# predict.py
import torch
from tokenizer import ChineseTokenizer, EnglishTokenizer
from model import TranslationModel
import config


def predict_sentence(zh_sentence, model, zh_tokenizer, en_tokenizer, device):
    """翻译单个中文句子"""
    model.eval()  # 切换到评估模式

    # 1. 预处理中文句子
    input_ids = zh_tokenizer.encode(zh_sentence, config.SEQ_LEN, add_sos_eos=False)
    src_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)  # 增加 Batch 维度

    # 2. 编码源语言 (只需要编码一次)
    src_pad_mask = (src_tensor == zh_tokenizer.pad_idx).to(device)
    with torch.no_grad():  # 推理不需要计算梯度
        memory = model.encode(src_tensor, src_pad_mask)

    # 3. 自回归生成
    # 初始化解码器输入：只有一个 <sos>
    ys = torch.tensor([[en_tokenizer.sos_idx]], dtype=torch.long).to(device)

    for i in range(config.SEQ_LEN):
        # 构建 Mask
        tgt_mask = model.transformer.generate_square_subsequent_mask(ys.size(1)).to(device)
        tgt_pad_mask = (ys == en_tokenizer.pad_idx).to(device)

        # 解码一步
        with torch.no_grad():
            out = model.decode(ys, memory, tgt_mask, tgt_pad_mask, src_pad_mask)

        # 取出最后一个词的概率分布，并预测概率最大的那个词 (Greedy Search)
        prob = out[:, -1]
        _, next_word = torch.max(prob, dim=1)
        next_word_idx = next_word.item()

        # 如果预测到了 <eos>，就结束生成
        if next_word_idx == en_tokenizer.eos_idx:
            break

        # 将新预测的词拼接到解码器输入中，下一步继续
        ys = torch.cat([ys, torch.tensor([[next_word_idx]], dtype=torch.long).to(device)], dim=1)

    # 4. 将生成的索引翻译回英文句子
    # ys[0] 是因为只有一个 batch，去掉 batch 维度
    # [1:] 是为了去掉开头的 <sos>
    translation = en_tokenizer.decode(ys[0].tolist())
    return translation


def run_translate_interface():
    """启动交互式翻译界面"""
    # 1. 加载设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 加载分词器
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')

    # 3. 加载模型
    model = TranslationModel(
        zh_tokenizer.vocab_size,
        en_tokenizer.vocab_size,
        zh_tokenizer.pad_idx,
        en_tokenizer.pad_idx
    ).to(device)

    # 加载训练好的权重
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt', map_location=device))
    print("模型加载成功！输入 'quit' 退出。")

    # 4. 交互循环
    while True:
        sent = input("\n请输入中文: ")
        if sent.lower() == 'quit':
            break
        if not sent.strip():
            continue

        translation = predict_sentence(sent, model, zh_tokenizer, en_tokenizer, device)
        print(f"翻译结果: {translation}")


if __name__ == '__main__':
    run_translate_interface()