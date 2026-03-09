import torch
from dataset import get_dataloader
from model import InputMethodModel
import config
from tokenizer import Tokenizer
from tqdm import tqdm
from predict import predict_batch

def evaluate(device, model, test_data):
    top1_total_acc=0
    top5_total_acc=0
    total_count=0
    for inputs,targets in tqdm(test_data,desc='评估中'):
        inputs=inputs.to(device)
        targets=targets.to(device)
        top5_index_list=predict_batch(inputs, model)
        for top5_index,target in zip(top5_index_list, targets):
            if top5_index[0]==target:
                top1_total_acc+=1
            if target in top5_index:
                top5_total_acc+=1
            total_count+=1
    return top1_total_acc/total_count, top5_total_acc/total_count

def run_evaluate():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载数据
    test_data=get_dataloader(train=False)
    #3.加载词表
    tokenizer=Tokenizer.from_vocab(config.MODELS/'vocab_txt')
    #4.加载模型
    model=InputMethodModel(tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS/'input_method_model.pth'))
    #5.评估逻辑
    top1_acc,top5_acc=evaluate(device,model,test_data)
    print(f'top_1:{top1_acc}')
    print(f'top_5:{top5_acc}')

if __name__ == '__main__':
    run_evaluate()