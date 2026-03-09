import torch
from tokenizer import Tokenizer
import config
from model import InputMethodModel


def predict_batch(result, model):
    model.eval()
    with torch.no_grad():
        output=model(result)
        _,top_i=torch.topk(output,k=5,dim=-1)
        output=top_i.tolist()
    return output

def predict(text,device,tokenizer,model):
    #1.处理输入
    inputs=tokenizer.encoder(text)
    result=torch.tensor([inputs],dtype=torch.long).to(device)
    #2.预测逻辑
    outputs=predict_batch(result,model)
    return tokenizer.decode(outputs[0])


def main():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载词表
    tokenizer=Tokenizer.from_vocab(config.MODELS/'vocab_txt')
    #3.加载模型
    model=InputMethodModel(tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(config.MODELS/'input_method_model.pth'))
    print('欢迎使用智能输入法！')
    print('请输入中文: (输入Q或q退出系统)')
    historical_input=''
    while True:
        inputs=input('中文:')
        if inputs in ['Q','q']:
            print('感谢使用')
            break
        if inputs.strip()=='':
            continue
        historical_input+=inputs
        output=predict(historical_input,device,tokenizer,model)
        print(f'历史输入:{historical_input}')
        print(f'预测结果:{output}')







if __name__ == '__main__':
    main()