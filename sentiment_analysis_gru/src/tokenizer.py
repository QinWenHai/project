import jieba
from tqdm import tqdm



class Tokenizer:
    token_unk='<UNK>'
    token_start='[CLS]'
    token_end='[SEP]'
    def __init__(self,vocab_list):
        self.vocab_list=vocab_list
        self.vocab_size=len(vocab_list)
        self.word2index={word:index  for index,word in enumerate(vocab_list)}
        self.index2word={index:word for index,word in enumerate(vocab_list)}
        self.unk_index=self.word2index[self.token_unk]
        self.start_index=self.word2index[self.token_start]
    @classmethod
    def tokenize(cls,text):
        return jieba.lcut(text)
    def encoder(self,text):
        tokens=self.tokenize(text)
        return [self.word2index.get(token,self.unk_index) for token in tokens]
    @classmethod
    def build_vocab(cls,sentences,vocab_path):
        vocab_set=set()
        for sentence in tqdm(sentences,desc='构建词表'):
            vocab_set.update(cls.tokenize(sentence))
            vocab_list=[cls.token_unk,cls.token_start,cls.token_end]+list(vocab_set)
            with open(vocab_path,'w',encoding='utf-8') as f:
                f.write('\n'.join(vocab_list))
    @classmethod
    def from_vocab(cls,vocab_path):
        with open(vocab_path,'r',encoding='utf-8') as f:
            vocab_list=[readline.strip() for readline in f.readlines()]
            return cls(vocab_list)