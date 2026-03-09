import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import config
from dataset import get_dataloader
from tokenizer import Tokenizer
from model import InputMethodModel
import time


def train_one_batch(device, train_data, criterion, model, optimizer):
    model.train()
    total_loss=0
    for inputs,targets in tqdm(train_data,desc='训练中'):
        inputs=inputs.to(device)
        targets=targets.to(device)
        outputs=model(inputs)
        loss=criterion(outputs,targets)
        total_loss+=loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return total_loss/len(train_data)

def train():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载数据
    train_data=get_dataloader()
    #3.加载词表
    tokenizer=Tokenizer.from_vocab(config.MODELS/'vocab_txt')
    #4.定义损失函数
    criterion=nn.CrossEntropyLoss()
    #5.加载模型
    model=InputMethodModel(tokenizer.vocab_size).to(device)
    #6.创建优化器
    optimizer=torch.optim.Adam(model.parameters(),lr=config.LEARNING_RATE)
    #7.tensorboard writer
    writer=SummaryWriter(log_dir=config.LOGS/time.strftime('%Y-%m-%d-%H-%M-%S'))
    #8.开始训练
    best_loss=float('inf')
    for epoch in range(1,1+config.EPOCHS):
        print('='*40,{epoch},'='*40)
        loss=train_one_batch(device,train_data,criterion,model,optimizer)
        print(f'loss:{loss:.4f}')
        writer.add_scalar('loss',loss,epoch)
        if loss<best_loss:
            loss=best_loss
            torch.save(model.state_dict(),config.MODELS/'input_method_model.pth')
            print('模型保存成功！！！')
        writer.close()







if __name__ == '__main__':
    train()



