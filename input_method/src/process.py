import pandas as pd
import config
from sklearn.model_selection import train_test_split
from tokenizer import Tokenizer


def build_data(tokenizer, sentences):
    index_sentence=[tokenizer.encoder(sentence) for sentence in sentences]
    dataset=[]
    for sentence in index_sentence:
        for i in range(len(sentence)-config.SEQ_LEM):
            inputs=sentence[i:i+config.SEQ_LEM]
            target=sentence[i+config.SEQ_LEM]
            dataset.append({'inputs':inputs,'target':target})
    return  dataset
def process():
    print('正在处理数据...')
    #1.加载数据
    data=pd.read_json(config.DATA_RAW/'synthesized_.jsonl',lines=True,orient='records',encoding='utf-8').sample(frac=0.1)
    #2.提取句子
    sentences=[]
    for dialog in data['dialog']:
        for sentence in dialog:
            sentences.append(sentence.split('：')[1])
    #3.划分数据集
    train_sentence,test_sentence=train_test_split(sentences,test_size=0.2,random_state=42)
    #4.构建词表
    Tokenizer.build_vocab(train_sentence,config.MODELS/'vocab_txt')
    #5.构建训练集和测试集
    tokenizer=Tokenizer.from_vocab(config.MODELS/'vocab_txt')
    train_data=build_data(tokenizer,train_sentence)
    test_data=build_data(tokenizer,test_sentence)
    #6.保存训练集和测试集
    pd.DataFrame(train_data).to_json(config.DATA_PRO/'train_json',lines=True,orient='records')
    pd.DataFrame(test_data).to_json(config.DATA_PRO/'test_json',lines=True,orient='records')
    print('处理完成！！！')





if __name__ == '__main__':
    process()