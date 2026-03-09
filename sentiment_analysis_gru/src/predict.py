import torch
from model import SentimentDataset
from tokenizer import Tokenizer
import config


def predict_batch(inputs, model):
    model.eval()
    with torch.no_grad():
        output=model(inputs)
        result=torch.sigmoid(output)
        return result[0].tolist()


def predict(text,model,tokenizer,device):
    #1.处理输入
    inputs=tokenizer.encoder(text)
    inputs=torch.tensor([inputs]).to(device)
    #2.预测逻辑
    output=predict_batch(inputs,model)
    return output[0]




def main():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载分词器
    tokenizer=Tokenizer.from_vocab(config.MODELS/'vocab.txt')
    #3.加载模型
    model=SentimentDataset(tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS/'my_model.pth'))
    print('欢迎使用情感分析模型')
    print('请输入评价：(输入Q或q退出系统)')
    while True:
        inputs=input('评价:')
        if inputs in ['Q','q']:
            print('感谢使用')
            break
        if inputs.strip()=='':
            continue
        output=predict(inputs, model, tokenizer, device)
        if output>0.5:
            print(f'好评 置信度:{output:.4f}')
        else:
            print(f'差评 置信度:{output:.4f}')







if __name__ == '__main__':
    main()




