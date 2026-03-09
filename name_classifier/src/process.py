import string
import config
from sklearn.model_selection import train_test_split

def process():
    #5.读取数据
    data= []
    with open(config.DATA_RAW/'name_classfication.txt', 'r', encoding='utf-8') as f:
        for line in f.readlines():
            if len(line)<=5:
                continue
            x=line.strip().split('\t')
            data.append(x)
    #6.切分数据集
    train_data,test_data=train_test_split(data,test_size=0.2,random_state=42)

    #7.保存数据集
    with open(config.DATA_PRO/'train.txt', 'w', encoding='utf-8') as f:
        for item in train_data:
            f.write('\t'.join(item)+'\n')
    with open(config.DATA_PRO/'test.txt', 'w', encoding='utf-8') as f:
        for item in test_data:
            f.write('\t'.join(item)+'\n')


if __name__ == '__main__':
    process()