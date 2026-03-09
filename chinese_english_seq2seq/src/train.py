import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import time
from dataset import get_dataloader
from model import EncoderDecoder
from tokenizer import ChineseTokenizer,EnglishTokenizer
import config
from tqdm import tqdm

def train_one_batch(train_data, model, criterion, optimizer, device):
    model.train()
    total_loss=0
    for inputs,targets in tqdm(train_data,desc='训练中'):
        inputs=inputs.to(device)
        targets=targets.to(device)
        decoder_inputs=targets[:,:-1]
        decoder_targets=targets[:,1:]
        #前向传播
        #编码阶段
        encoder_output,encoder_hidden=model.encoder(inputs)
        #解码阶段
        #缓存解码输出
        decoder_output_list= []
        #准备隐藏状态
        decoder_hidden=encoder_hidden.unsqueeze(0)
        for i in range(decoder_inputs.shape[1]):
            decoder_input=decoder_inputs[:,i].unsqueeze(1)
            decoder_output,decoder_hidden=model.decoder(decoder_input,decoder_hidden,encoder_output)
            decoder_output_list.append(decoder_output)
        decoder_outputs=torch.cat(decoder_output_list,dim=1)
        decoder_outputs=decoder_outputs.reshape(-1,decoder_outputs.shape[-1])
        decoder_target=decoder_targets.reshape(-1)
        loss=criterion(decoder_outputs,decoder_target)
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
    #3.加载分词器
    chinese_tokenizer=ChineseTokenizer.from_vocab(config.MODELS/'chinese.txt')
    english_tokenizer=EnglishTokenizer.from_vocab(config.MODELS/'english.txt')
    #4.加载模型
    model=EncoderDecoder(ch_vocab_size=chinese_tokenizer.vocab_size,
                         en_vocab_size=english_tokenizer.vocab_size,
                         ch_padding_idx=chinese_tokenizer.pad_token_index,
                         en_padding_idx=english_tokenizer.pad_token_index).to( device)
    #5.创建损失函数
    criterion=nn.CrossEntropyLoss(ignore_index=english_tokenizer.pad_token_index)
    #5.创建优化器
    optimizer=torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    #6.开始训练
    writer=SummaryWriter(log_dir=config.LOGS / time.strftime('%Y-%m-%d-%H-%M-%S'))
    best_loss=float('inf')
    for epoch in range(1,1+config.EPOCHS):
        print('='*30,{epoch},'='*30)
        loss=train_one_batch(train_data,model,criterion,optimizer,device)
        print(f'loss:{loss:.4f}')
        writer.add_scalar('loss',loss,epoch)
        #保存模型
        if loss<best_loss:
            best_loss=loss
            torch.save(model.state_dict(),config.MODELS/'translate_model.pth')
            print('模型保存成功！')
    writer.close()


if __name__ == '__main__':
    train()