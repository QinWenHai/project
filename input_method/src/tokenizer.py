import jieba
from tqdm import tqdm
class Tokenizer:
    unk_token='unk'
    pad_token='pad'
    def __init__(self,vocab_list):
        self.vocab_list=vocab_list
        self.vocab_size=len(vocab_list)
        self.word2index={word : index for index,word in enumerate(vocab_list)}
        self.index2word={index : word for index,word in enumerate(vocab_list)}
        self.unk_token_index=self.word2index.get(self.unk_token)
        self.pad_token_index=self.word2index.get(self.pad_token)
    @classmethod
    def tokenizer(cls,text):
        return jieba.lcut(text)

    def encoder(self,text):
        tokens=self.tokenizer(text)
        return [self.word2index.get(token,self.unk_token_index) for token in tokens]
    @classmethod
    def build_vocab(cls, sentences,vocab_path):
        vocab_set=set()
        for sentence in tqdm(sentences,desc='构建词表'):
            vocab_set.update(cls.tokenizer(sentence))
        vocab_list=[cls.pad_token,cls.unk_token]+list(vocab_set)
        #保存词表
        with open(vocab_path,'w',encoding='utf-8') as f:
            f.write('\n'.join(vocab_list))
    @classmethod
    def from_vocab(cls,vocab_path):
        with open(vocab_path,'r',encoding='utf-8') as f:
            vocab_list=[readline.strip() for readline in f.readlines()]
            return cls(vocab_list)

    def decode(self,indexes):
        return [self.index2word[index] for index in indexes]














