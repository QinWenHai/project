import torch
from nltk.translate import bleu_score

from predict import predict_batch
from model import EncoderDecoder
from dataset import get_dataloader
import config
from tokenizer import ChineseTokenizer,EnglishTokenizer


def evaluate(test_data, model, device, en_tokenizer):
    predicts= []
    references= []
    for inputs,targets in test_data:
        inputs=inputs.to(device)
        targets=targets.tolist()
        predict_list=predict_batch(device,model,en_tokenizer,inputs)
        predicts.extend(predict_list)
        references.extend([[target[1:target.index(en_tokenizer.eos_token_index)]] for target in targets])
    return bleu_score.corpus_bleu(references,predicts)





def evaluates():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载分词器
    ch_tokenizer=ChineseTokenizer.from_vocab(config.MODELS/'chinese.txt')
    en_tokenizer=EnglishTokenizer.from_vocab(config.MODELS/'english.txt')
    #3.加载模型
    model=EncoderDecoder(ch_vocab_size=ch_tokenizer.vocab_size,
                         en_vocab_size=en_tokenizer.vocab_size,
                         ch_padding_idx=ch_tokenizer.pad_token_index,
                         en_padding_idx=en_tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(config.MODELS/'translate_model.pth'))
    #4.加载数据
    test_data=get_dataloader(train=False)
    blue=evaluate(test_data,model,device,en_tokenizer)
    print(f'blue:{blue}')


if __name__ == '__main__':
    evaluates()
