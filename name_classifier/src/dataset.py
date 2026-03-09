from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset,DataLoader
import config
import pandas as pd
import torch



class NameDataset(Dataset):
    def __init__(self,path):
        self.data=pd.read_csv(path,sep='\t',encoding='utf-8',usecols=[0,1],names=['name','country'])
    def __len__(self):
        return len(self.data)
    def __getitem__(self, item):
        inputs=self.data.iloc[item]['name']
        target=self.data.iloc[item]['country']
        #样本inputs one-hot编码张量化
        inputs_tensor=torch.zeros(len(inputs),config.LEN_ASC)
        for i,letter in enumerate(inputs):
            inputs_tensor[i][config.ASC_LETT.find(letter)]=1
        #样本target 张量化
        target_tensor=torch.tensor(config.COUNTRY.index(target),dtype=torch.long)
        return inputs_tensor,target_tensor

def collate_fn(batch):
    inputs=[item[0] for item in batch]
    targets=[item[1] for item in batch]
    inputs_tensor=pad_sequence(inputs,batch_first=True,padding_value=0)
    targets_tensor=torch.stack(targets)
    return inputs_tensor,targets_tensor

def get_dataloader(train=True):
    dataset=NameDataset(config.DATA_PRO / ('train.txt' if train else 'test.txt'))
    return DataLoader(dataset,batch_size=config.BATCH_SIZE,shuffle=True,collate_fn=collate_fn)












if __name__ == '__main__':
    dataloader=get_dataloader(train=True)
    for inputs,targets in dataloader:
        print(inputs.shape)
        print(targets.shape)
        break











