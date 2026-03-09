import torch
import torch.nn as nn
import config
class Model(nn.Module):
    def __init__(self,vocab_size,num_classes):
        super().__init__()
        self.gru=nn.GRU(input_size=vocab_size,hidden_size=config.HIDDEN_SIZE,num_layers=1,batch_first=True)
        self.linear=nn.Linear(in_features=config.HIDDEN_SIZE,out_features=num_classes)
        self.softmax=nn.LogSoftmax(dim=-1)
    def forward(self,x):
        output_x,_=self.gru(x)
        output_x=output_x[:,-1,:]
        output=self.linear(output_x)
        return output


