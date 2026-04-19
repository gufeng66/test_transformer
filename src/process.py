# process.py
import pandas as pd
from sklearn.model_selection import train_test_split  # 用于划分训练/测试集
from tokenizer import ChineseTokenizer, EnglishTokenizer
import config


def process():
    print("开始数据预处理...")

    # 1. 读取数据
    # 假设 cmn.txt 格式为: "英文句子\t中文句子\t(其他信息)"
    # 我们只取前两列
    df = pd.read_csv(
        config.RAW_DATA_DIR / 'cmn.txt',
        sep='\t',
        header=None,
        usecols=[0, 1],
        names=['en', 'zh']
    )

    # 2. 数据清洗
    df = df.dropna()  # 删除空行
    # 删除只有空格的无效行
    df = df[df['en'].str.strip().ne('') & df['zh'].str.strip().ne('')]

    # 3. 划分训练集和测试集 (8:2)
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # 4. 构建并保存词表 (只基于训练集构建，防止数据泄露)
    print("正在构建英文词表...")
    EnglishTokenizer.build_vocab(train_df['en'].tolist(), config.PROCESSED_DATA_DIR / 'en_vocab.txt')

    print("正在构建中文词表...")
    ChineseTokenizer.build_vocab(train_df['zh'].tolist(), config.PROCESSED_DATA_DIR / 'zh_vocab.txt')

    # 5. 加载刚刚构建好的分词器
    en_tokenizer = EnglishTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'en_vocab.txt')
    zh_tokenizer = ChineseTokenizer.from_vocab(config.PROCESSED_DATA_DIR / 'zh_vocab.txt')

    # 6. 将文本转换为索引 (Encoding)
    # 注意：
    # - 源语言 (中文)：通常不加 <sos/eos>
    # - 目标语言 (英文)：在训练时需要 <sos> 作为解码器输入，<eos> 作为结束标志
    print("正在编码训练集...")
    train_df['en'] = train_df['en'].apply(
        lambda x: en_tokenizer.encode(x, seq_len=config.SEQ_LEN, add_sos_eos=True)
    )
    train_df['zh'] = train_df['zh'].apply(
        lambda x: zh_tokenizer.encode(x, seq_len=config.SEQ_LEN, add_sos_eos=False)
    )

    print("正在编码测试集...")
    test_df['en'] = test_df['en'].apply(
        lambda x: en_tokenizer.encode(x, seq_len=config.SEQ_LEN, add_sos_eos=True)
    )
    test_df['zh'] = test_df['zh'].apply(
        lambda x: zh_tokenizer.encode(x, seq_len=config.SEQ_LEN, add_sos_eos=False)
    )

    # 7. 保存处理后的数据 (JSONL 格式，适合逐行读取)
    train_df.to_json(config.PROCESSED_DATA_DIR / 'indexed_train.jsonl', orient='records', lines=True)
    test_df.to_json(config.PROCESSED_DATA_DIR / 'indexed_test.jsonl', orient='records', lines=True)

    print("数据处理完成！")


if __name__ == '__main__':
    # 确保目录存在
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    process()