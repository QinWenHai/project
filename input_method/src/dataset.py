import pandas as pd
from torch.utils.data import Dataset,DataLoader
import config
import torch


class InputMethodDataset(Dataset):
    def __init__(self, path):
        self.data=pd.read_json(path,lines=True,orient='records').to_dict(orient='records')
    def __len__(self):
        return len(self.data)
    def __getitem__(self, item):
        inputs_tensor=torch.tensor(self.data[item]['inputs'],dtype=torch.long)
        target_tensor=torch.tensor(self.data[item]['target'],dtype=torch.long)
        return inputs_tensor,target_tensor

def get_dataloader(train=True):
    path=config.DATA_PRO/('train_json' if train else 'test_json')
    dataset=InputMethodDataset(path)
    return DataLoader(dataset,batch_size=config.BATCH_SIZE,shuffle=True)







if __name__ == '__main__':
    dataloader=get_dataloader(train=True)
    for inputs,target in dataloader:
        print(inputs.shape)
        print(target.shape)
        break