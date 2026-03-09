import pandas as pd
import config
from sklearn.model_selection import train_test_split
from tokenizer import Tokenizer
def process():
    #1.加载数据
    data=pd.read_csv(config.DATA_RAW/'online_shopping_10_cats.csv',encoding='utf-8',usecols=['label','review']).dropna()
    #2.划分数据集
    train_data,test_data=train_test_split(data,test_size=0.2,stratify=data['label'])
    #3.构建词表
    Tokenizer.build_vocab(train_data['review'].tolist(),config.MODELS/'vocab.txt')
    #4.加载tokenizer
    tokenizer=Tokenizer.from_vocab(config.MODELS/'vocab.txt')
    #构建训练集和测试集
    train_data['review']=train_data['review'].apply(lambda x:tokenizer.encoder(x))
    test_data['review']=test_data['review'].apply(lambda x:tokenizer.encoder(x))
    #保存数据集
    train_data.to_json(config.DATA_PRO/'train.json',lines= True,orient='records')
    test_data.to_json(config.DATA_PRO/'test.json',lines= True,orient='records')

if __name__ == '__main__':
    process()