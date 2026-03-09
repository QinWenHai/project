import torch
from torch.utils.tensorboard import SummaryWriter
import time
from dataset import get_dataset
from model import MyModel
import torch.nn as nn
import config
from tqdm import tqdm

def train_one_batch(train_data, model, criterion, optimizer, device):
    model.train()
    total_loss=0
    for batch in tqdm(train_data,desc='训练中'):
        inputs={k:v.to(device)  for k,v in batch.items()}
        labels=inputs.pop('labels').to(dtype=torch.float32)
        outputs=model(**inputs)
        loss=criterion(outputs,labels)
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
    #3.加载模型
    model=MyModel().to(device)
    #4.定义损失函数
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
            print('模型保存成功')
        writer.close()

if __name__ == '__main__':
    train()
