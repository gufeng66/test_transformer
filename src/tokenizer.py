# tokenizer.py
from abc import ABC, abstractmethod  # 用于定义抽象基类
from nltk import word_tokenize  # NLTK 英文分词工具
from nltk.tokenize.treebank import TreebankWordDetokenizer  # 英文分词还原
from tqdm import tqdm  # 进度条库


class BaseTokenizer(ABC):
    """
    分词器基类，定义通用接口和特殊符号（中英文通用）。
    """
    # 特殊 Token 定义
    unk_token = '<unk>'  # 未知词：当词不在词表中时使用
    pad_token = '<pad>'  # 填充符：用于将不同长度的句子补齐到相同长度
    sos_token = '<sos>'  # 句子起始符 (Start of Sentence)
    eos_token = '<eos>'  # 句子结束符 (End of Sentence)

    @staticmethod
    @abstractmethod
    def tokenize(sentence):
        """抽象方法：具体的分词逻辑（中英文不同，由子类实现）"""
        pass

    @abstractmethod
    def decode(self, indexes):
        """抽象方法：将索引还原为句子（中英文不同，由子类实现）"""
        pass

    @classmethod
    def build_vocab(cls, sentences, vocab_file):
        """
        构建词表并保存到文件。
        流程：读取所有句子 -> 分词 -> 统计唯一词 -> 加入特殊 Token -> 保存。
        """
        unique_words = set()
        # 1. 遍历所有句子进行分词，收集所有出现过的词
        for sentence in tqdm(sentences, desc='正在构建词表'):
            for word in cls.tokenize(sentence):
                unique_words.add(word)

        # 2. 构建最终词表列表：特殊 Token 排在最前面
        vocab_list = [cls.pad_token, cls.unk_token, cls.sos_token, cls.eos_token] + list(unique_words)

        # 3. 保存到文件
        with open(vocab_file, 'w', encoding='utf-8') as f:
            for word in vocab_list:
                f.write(word + '\n')

    def __init__(self, vocab_list):
        """初始化：通过词表列表建立 词->索引 和 索引->词 的映射"""
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)

        # 核心映射字典
        self.word2index = {word: i for i, word in enumerate(vocab_list)}
        self.index2word = {i: word for i, word in enumerate(vocab_list)}

        # 缓存特殊 Token 的索引，方便后续使用
        self.unk_idx = self.word2index[self.unk_token]
        self.pad_idx = self.word2index[self.pad_token]
        self.sos_idx = self.word2index[self.sos_token]
        self.eos_idx = self.word2index[self.eos_token]

    @classmethod
    def from_vocab(cls, vocab_file):
        """类方法：从已保存的词表文件加载分词器"""
        with open(vocab_file, 'r', encoding='utf-8') as f:
            vocab_list = [line.strip() for line in f.readlines()]
        return cls(vocab_list)

    def encode(self, sentence, seq_len, add_sos_eos=False):
        """
        将一句话转换为索引列表。
        :param add_sos_eos: 是否在句首加 <sos>，句尾加 <eos>
        """
        # 1. 分词
        tokens = self.tokenize(sentence)

        # 2. 转索引 (OOV 词转成 <unk>)
        indexes = [self.word2index.get(token, self.unk_idx) for token in tokens]

        # 3. 处理 <sos> 和 <eos>
        if add_sos_eos:
            # 预留两个位置给 sos 和 eos，截断过长的句子
            indexes = indexes[:seq_len - 2]
            indexes = [self.sos_idx] + indexes + [self.eos_idx]
        else:
            indexes = indexes[:seq_len]

        # 4. Padding (填充) 到固定长度
        padding_len = seq_len - len(indexes)
        indexes += [self.pad_idx] * padding_len

        return indexes


# ---------------------- 中文分词器 ----------------------
class ChineseTokenizer(BaseTokenizer):
    @staticmethod
    def tokenize(sentence):
        """中文分词策略：按字拆分 (Char-level)"""
        return list(sentence)

    def decode(self, indexes):
        """中文还原：直接拼接字符即可"""
        words = []
        for i in indexes:
            # 遇到特殊符号（除了 <unk>）通常就停止或者忽略
            if i == self.eos_idx or i == self.sos_idx or i == self.pad_idx:
                continue
            words.append(self.index2word[i])
        return ''.join(words)


# ---------------------- 英文分词器 ----------------------
class EnglishTokenizer(BaseTokenizer):
    @staticmethod
    def tokenize(sentence):
        """英文分词策略：使用 NLTK 的 word_tokenize (Word-level)"""
        return word_tokenize(sentence.lower())  # 转小写以减少词表大小

    def decode(self, indexes):
        """英文还原：使用 Detokenizer 处理标点空格等问题"""
        words = []
        for i in indexes:
            if i == self.eos_idx or i == self.sos_idx or i == self.pad_idx:
                continue
            words.append(self.index2word[i])
        return TreebankWordDetokenizer().detokenize(words)