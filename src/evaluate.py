# evaluate.py
import torch
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

import config
from tokenizer import ChineseTokenizer, EnglishTokenizer
from model import TranslationModel
from dataset import get_dataloader
from predict import predict_sentence  # 这里我们需要稍微改写一下 predict 以支持 batch


# 为了评估效率，我们重写一个支持 Batch 的预测函数 (简化版 greedy decode)
def evaluate_batch():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载工具
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')

    # 加载模型
    model = TranslationModel(
        zh_tokenizer.vocab_size,
        en_tokenizer.vocab_size,
        zh_tokenizer.pad_idx,
        en_tokenizer.pad_idx
    ).to(device)
    model.load_state_dict(torch.load(config.MODELS_DIR / 'model.pt', map_location=device))
    model.eval()

    dataloader = get_dataloader(train=False)

    references = []  # 存放真实的翻译 (References)
    hypotheses = []  # 存放模型生成的翻译 (Hypotheses)

    print("开始评估...")

    # 注意：为了代码简洁，这里演示逐个样本生成 (实际生产可用 Batch 生成加速)
    for src, tgt in tqdm(dataloader):
        # 这里为了简单，我们只取一个 batch 里的第一个样本做演示，
        # 或者你可以把 predict_sentence 改成 batch 版本
        # 这里简化处理：循环 batch 内的每个样本
        for i in range(src.shape[0]):
            # 1. 获取真实标签 (Reference)
            # 将 tgt 转为 list，并去掉 <sos>, <eos>, <pad>
            tgt_list = tgt[i].tolist()
            ref_tokens = []
            for idx in tgt_list:
                if idx == en_tokenizer.sos_idx: continue
                if idx == en_tokenizer.eos_idx or idx == en_tokenizer.pad_idx: break
                ref_tokens.append(en_tokenizer.index2word[idx])

            # corpus_bleu 要求 references 是 list of lists (因为可能有多个参考译文)
            references.append([ref_tokens])

            # 2. 获取模型预测 (Hypothesis)
            # 我们需要把 src[i] 还原回中文句子，再调用之前的 predict 函数 (稍微有点绕，但为了复用代码)
            # 更高效的做法是直接在 tensor 上操作，但这里为了清晰
            zh_sent = zh_tokenizer.decode(src[i].tolist())
            # 注意：这里调用 predict_sentence 内部会重新 encode，效率较低，仅作演示
            # 实际评估建议写一个直接接收 tensor 的 decode 函数
            en_pred = predict_sentence(zh_sent, model, zh_tokenizer, en_tokenizer, device)
            hyp_tokens = en_pred.split()  # 简单按空格切分

            hypotheses.append(hyp_tokens)

    # 计算 BLEU-4
    bleu_score = corpus_bleu(references, hypotheses)
    print(f"BLEU-4 Score: {bleu_score:.4f}")


if __name__ == '__main__':
    # 注意：运行此评估前，请确保已经运行过 train.py 保存了 model.pt
    # 并且确保 nltk 已经下载了 punkt (import nltk; nltk.download('punkt'))
    pass
    evaluate_batch() # 取消注释以运行