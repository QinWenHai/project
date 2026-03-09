from datasets import load_from_disk
import config
from torch.utils.data import DataLoader



def get_dataset(train=True):
    path=str(config.DATA_PRO/('train' if train else 'test'))
    dataset_dict=load_from_disk(path)
    dataset_dict.set_format(type='torch')
    dataloader=DataLoader(dataset_dict,batch_size=config.BATCH_SIZE,shuffle=True)
    return dataloader

if __name__ == '__main__':
    train_datar=get_dataset()
    print(len(train_datar))
    for batch in train_datar:
        for key,value in batch.items():
            print(key,value.shape)
        break
