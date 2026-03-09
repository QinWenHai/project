import torch.nn as nn
import config
import torch
class SentimentDataset(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.embedding=nn.Embedding(num_embeddings=vocab_size,embedding_dim=config.EMBEDDING_DIM,padding_idx=0)
        self.gru=nn.GRU(input_size=config.EMBEDDING_DIM,hidden_size=config.HIDDEN_SIZE,batch_first=True)
        self.linear=nn.Linear(in_features=config.HIDDEN_SIZE,out_features=1)
    def forward(self,inputs):
        embedding=self.embedding(inputs)
        outputs,_=self.gru(embedding)
        output=self.linear(outputs[:,-1,:])
        return output



if __name__ == '__main__':
    x=torch.randint(1,10,(3,5))
    model=SentimentDataset(vocab_size=100)
    output=model(x)
    print(output)