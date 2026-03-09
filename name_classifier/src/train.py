import torch
from torch.utils.tensorboard import SummaryWriter
import time
from dataset import get_dataloader
from model import Model
import torch.nn as nn
import config
from tqdm import tqdm

def train_one_batch(train_data, model, criterion, optimizer, device):
    model.train()
    total_loss=0
    for inputs,targets in tqdm(train_data,desc='训练中'):
        inputs=inputs.to(device)
        targets=targets.to(device)
        output=model(inputs)
        loss=criterion(output,targets)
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
    train_data=get_dataloader()
    #3.加载模型
    model=Model(vocab_size=config.LEN_ASC,num_classes=config.LEN_COUNTRY)
    model.to(device)
    #4.定义损失函数
    criterion=nn.CrossEntropyLoss()
    #5.创建优化器
    optimizer=torch.optim.Adam(model.parameters(),lr=config.LEARNING_RATE)
    #6.tensorboard writer
    writer=SummaryWriter(log_dir=config.LOGS/time.strftime('%Y-%m-%d-%H-%M-%S'))
    best_loss=float('inf')
    for epoch in range(1,1+config.EPOCHS):
        print('='*30,{epoch},'='*30)
        loss=train_one_batch(train_data,model,criterion,optimizer,device)
        print(f'loss:{loss}')
        writer.add_scalar('loss',loss,epoch)
        #保存模型
        if loss<best_loss:
            best_loss=loss
            torch.save(model.state_dict(),config.MODELS/'name_classifier_model.pth')
            print('模型保存成功')
        writer.close()


if __name__ == '__main__':
    train()