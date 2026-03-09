import torch.nn as nn
import torch
from dataset import get_dataloader
from model import Model
import config


def predict(model, input_tensor):
    with torch.no_grad():
        model.eval()
        output=model(input_tensor)
        top_n,top_i=output.topk(k=3,dim=-1)
        for i in range(3):
            value=top_n[0][i]
            category_idx=top_i[0][i]
            category=config.COUNTRY[category_idx]
        return value, category

def run_predict(text, model, device):

    #4.处理输入数据
    input_tensor=torch.zeros(len(text),config.LEN_ASC)
    for i,letter in enumerate(text):
        input_tensor[i][config.ASC_LETT.find(letter)]=1
        input_tensor=input_tensor.to(device)
    input_tensor=input_tensor.unsqueeze(0)
    #5.预测逻辑
    value,output=predict(model,input_tensor)
    return value, output


def main():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #3.加载模型
    model=Model(vocab_size=config.LEN_ASC,num_classes=config.LEN_COUNTRY).to(device)
    model.load_state_dict(torch.load(config.MODELS/'name_classifier_model.pth'))

    print('欢迎使用人名分类器！')
    print('请输入词语英文人名: (输入Q或q退出系统)')
    while True:
        inputs=input('请输入:')
        if inputs in ['Q','q']:
            print('感谢使用')
            break
        if inputs.strip()=='':
            continue
        value, output=run_predict(inputs, model, device)
        print(f'预测值:{value:.4f}  预测国家:{output}')












if __name__ == '__main__':
    main()