import torch.nn as nn
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset,DataLoader
import pandas as pd
import config
class ChineseEnglishDataset(Dataset):
    def __init__(self,path):
        self.data=pd.read_json(path,lines=True,orient='records',encoding='utf-8').to_dict(orient='records')
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        chinese_index=torch.tensor(self.data[index]['chinese'],dtype=torch.long)
        english_index=torch.tensor(self.data[index]['english'],dtype=torch.long)
        return chinese_index,english_index

def collate_fn(batch):
    chinese=[item[0] for item in batch]
    english=[item[1] for item in batch]
    chinese_tensor=pad_sequence(chinese,batch_first=True,padding_value=0)
    english_tensor=pad_sequence(english,batch_first=True,padding_value=0)
    return chinese_tensor,english_tensor


def get_dataloader(train=True):
    path=config.DATA_PRO / ('train.json' if train else 'test.json')
    dataset=ChineseEnglishDataset(path)
    return DataLoader(dataset,batch_size=config.BATCH_SIZE,shuffle=True,collate_fn=collate_fn)


if __name__ == '__main__':
    dataset=get_dataloader()
    print(len(dataset))
    for chinese_index,english_index in dataset:
        print(chinese_index.shape)
        print(english_index.shape)
        break

