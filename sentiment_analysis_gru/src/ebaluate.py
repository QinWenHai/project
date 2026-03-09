import torch
from dataset import get_dataset
from model import SentimentDataset
from tokenizer import Tokenizer
import config
from tqdm import tqdm
from predict import predict_batch


def evaluates(test_data, model, device):
    total_count=0
    correct_count=0
    for inputs, targets in tqdm(test_data,desc='评估中'):
        inputs=inputs.to(device)
        output=predict_batch(inputs,model)
        for result,target in zip(output,targets):
            result=1 if result>0.5 else 0
            if result==target:
                correct_count+=1
            total_count+=1
    return correct_count/total_count
def evaluate():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载数据
    test_data=get_dataset(train=False)
    #3.加载分词器
    tokenizer=Tokenizer.from_vocab(config.MODELS/'vocab.txt')
    #4.加载模型
    model=SentimentDataset(tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS/'my_model.pth'))
    #5.评估逻辑
    acc=evaluates(test_data,model,device)
    print(f'acc:{acc:.4f}')


if __name__ == '__main__':
    evaluate()