import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import time
import config
from model import SentimentDataset
from dataset import get_dataset
from tokenizer import Tokenizer
from tqdm import tqdm

def train_one_batch(train_data, model, criterion, optimizer, device):
    model.train()
    total_loss=0
    for inputs,targets in tqdm(train_data,desc='训练中'):
        inputs=inputs.to(device)
        targets=targets.to(device)
        outputs=model(inputs)
        outputs=outputs.reshape(-1)
        loss=criterion(outputs,targets)
        total_loss+=loss.item()
        #反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return total_loss/len(train_data)


def train():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载数据
    train_data=get_dataset()
    #3.加载分词器
    tokenizer=Tokenizer.from_vocab(config.MODELS/'vocab.txt')
    #3.加载模型
    model=SentimentDataset(vocab_size=tokenizer.vocab_size).to(device)
    criterion=nn.BCEWithLogitsLoss()
    #5.定义优化器
    optimizer=torch.optim.Adam(model.parameters(),lr=config.LEARNING_RATE)
    #6.开始训练
    writer=SummaryWriter(log_dir=config.LOGS/time.strftime('%Y-%m-%d-%H-%M-%S'))
    best_loss=float('inf')
    for epoch in range(1,1+config.EPOCHS):
        print('='*40,epoch,'='*40)
        loss=train_one_batch(train_data,model,criterion,optimizer,device)
        print(f'loss:{loss:.4f}')
        writer.add_scalar('loss',loss,epoch)
        #保存模型
        if loss<best_loss:
            best_loss=loss
            torch.save(model.state_dict(),config.MODELS/'my_model.pth')
            print('模型保存成功！')
        writer.close()

if __name__ == '__main__':
    train()