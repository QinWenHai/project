import torch
from transformers import AutoTokenizer
import config
from model import MyModel


def predict_batch(model, inputs):
    model.eval()
    with torch.no_grad():
        output=model(**inputs)
        result=torch.sigmoid(output)
        return result.tolist()


def predict(text,device,tokenizer,model):
    #1.处理输入
    inputs=tokenizer(text,padding='max_length',truncation=True,max_length=config.MAX_LENGTH,return_tensors='pt')
    #2.预测逻辑
    inputs={k: v.to(device) for k,v in inputs.items()}
    result=predict_batch(model,inputs)
    return result[0]


def main():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载分词器
    tokenizer=AutoTokenizer.from_pretrained('bert-base-chinese')
    #3.加载模型
    model=MyModel().to(device)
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
        output=predict(inputs,device,tokenizer,model)
        if output>0.5:
            print(f'好评 置信度:{output:.4f}')
        else:
            print(f'差评 置信度:{output:.4f}')










if __name__ == '__main__':
    main()
