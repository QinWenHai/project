from nltk import TreebankWordTokenizer, TreebankWordDetokenizer
from tqdm import tqdm



class Tokenizer:
    unk_token='<UNK>'
    sos_token='<SOS>'
    eos_token='<EOS>'
    pad_token='<PAD>'
    def __init__(self,vocab_list):
        self.vocab_list=vocab_list
        self.vocab_size=len(vocab_list)
        self.word2index={word : index for index,word in enumerate(vocab_list)}
        self.index2word={index : word for index,word in enumerate(vocab_list)}
        self.unk_token_index=self.word2index[self.unk_token]
        self.pad_token_index=self.word2index[self.pad_token]
        self.sos_token_index=self.word2index[self.sos_token]
        self.eos_token_index=self.word2index[self.eos_token]
    @classmethod
    def tokenize(cls,text)-> list[str]:
        pass

    def encoder(self,text,sos_eos=False):
        token=self.tokenize(text)
        if sos_eos:
            token=[self.sos_token]+token+[self.eos_token]
        return [self.word2index.get(token,self.unk_token_index) for token in token]
    @classmethod
    def build_vocab(cls,sentences,vocab_path):
        vocab_set=set()
        for sentence in tqdm(sentences,desc='构建词表'):
            vocab_set.update(cls.tokenize(sentence))
        vocab_list=[cls.pad_token,cls.unk_token,cls.sos_token,cls.eos_token]+list(vocab_set)
        with open(vocab_path,'w',encoding='utf-8') as f:
            f.write('\n'.join(vocab_list))
    @classmethod
    def from_vocab(cls,vocab_path):
        with open(vocab_path,'r',encoding='utf-8') as f:
            vocab_list=[line.strip() for line in f.readlines()]
        return cls(vocab_list)

class ChineseTokenizer(Tokenizer):
    @classmethod
    def tokenize(cls,text)-> list[str]:
        return list(text)

class EnglishTokenizer(Tokenizer):
    tokenizer=TreebankWordTokenizer()
    detokenizer=TreebankWordDetokenizer()
    @classmethod
    def tokenize(cls,text)-> list[str]:
        return cls.tokenizer.tokenize(text)
    def decoder(self,indexes):
        tokens=[self.index2word[index] for index in indexes]
        return self.detokenizer.detokenize(tokens)
