import torch
from tensorflow.python.distribute.strategy_combinations import mirrored_strategy_with_cpu_1_and_2

from dataset import get_dataloader
from model import Model
import config
from tqdm import tqdm

def evaluate(device, model, test_data):
    model.eval()
    with torch.no_grad():
        total_count=0
        total_correct=0
        for inputs, targets in tqdm(test_data,desc='评估中'):
            inputs=inputs.to(device)
            targets=targets.to(device)
            outputs=model(inputs)
            result=torch.argmax(outputs,dim=-1)
            for output,target in zip(result,targets):
                if output==target:
                    total_correct+=1
                total_count+=1
        return total_correct/total_count


def run_evaluate():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载数据
    test_data=get_dataloader(train=False)
    #3.加载模型
    model=Model(vocab_size=len(config.ASC_LETT),num_classes=len(config.COUNTRY)).to(device)
    model.load_state_dict(torch.load(config.MODELS/'name_classifier_model.pth'))
    #4.评估逻辑
    acc=evaluate(device,model,test_data)
    print(f'acc:{acc:.4f}')


if __name__ == '__main__':
    run_evaluate()