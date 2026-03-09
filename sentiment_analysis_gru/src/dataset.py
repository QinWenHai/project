from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset,DataLoader
import pandas as pd
import config
import torch


class SentimentDataset(Dataset):
    def __init__(self, path):
        self.data=pd.read_json(path,lines=True,orient='records').to_dict(orient='records')
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        inputs=torch.tensor(self.data[index]['review'],dtype=torch.long)
        targets=torch.tensor(self.data[index]['label'],dtype=torch.long)
        return inputs,targets

def collate_fn(batch):
    input_x=[item[0] for item in batch]
    target_y=[item[1].item() for item in batch]
    input_tensor=pad_sequence(input_x,batch_first=True,padding_value=0)
    target_tensor=torch.tensor(target_y,dtype=torch.float32)
    return input_tensor,target_tensor



def get_dataset(train=True):
    path=config.DATA_PRO/('train.json' if train else 'test.json')
    datasets=SentimentDataset(path)
    return DataLoader(datasets,batch_size=config.BATCH_SIZE,shuffle=True,collate_fn=collate_fn)


if __name__ == '__main__':
    dataloader=get_dataset()
    print(len(dataloader))
    for inputs, targets in dataloader:
        print(inputs.shape)
        print(targets)
        break