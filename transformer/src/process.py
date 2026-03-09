import pandas as pd
import config
from sklearn.model_selection import train_test_split
from tokenizer import ChineseTokenizer,EnglishTokenizer
def process():
    print('数据处理中...')
    #1.加载数据集
    data=pd.read_csv(config.DATA_RAW/'cmn.txt',sep='\t',encoding='utf-8',names=['english','chinese'],usecols=[0,1])
    #2.划分数据集
    train_data,test_data=train_test_split(data,test_size=0.2,random_state=42)
    #3.构建词表
    ChineseTokenizer.build_vocab(train_data['chinese'],config.MODELS/'chinese.txt')
    EnglishTokenizer.build_vocab(train_data['english'],config.MODELS/'english.txt')
    #4.构建分词器
    chinese_tokenizer=ChineseTokenizer.from_vocab(config.MODELS/'chinese.txt')
    english_tokenizer=EnglishTokenizer.from_vocab(config.MODELS/'english.txt')
    #5.构建训练集
    train_data['chinese']=train_data['chinese'].apply(lambda x: chinese_tokenizer.encoder(x,sos_eos=False))
    train_data['english']=train_data['english'].apply(lambda x: english_tokenizer.encoder(x,sos_eos=True))
    #6.构建测试集
    test_data['chinese']=test_data['chinese'].apply(lambda x: chinese_tokenizer.encoder(x,sos_eos=False))
    test_data['english']=test_data['english'].apply(lambda x: english_tokenizer.encoder(x,sos_eos=True))
    #7.保存数据集
    train_data.to_json(config.DATA_PRO/'train.json',orient='records',lines=True)
    test_data.to_json(config.DATA_PRO/'test.json',orient='records',lines=True)
    print('数据处理完成！')






if __name__ == '__main__':
    process()