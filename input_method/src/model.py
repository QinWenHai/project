import torch
import torch.nn as nn
import config
class InputMethodModel(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.embedding=nn.Embedding(num_embeddings=vocab_size,embedding_dim=config.EMBEDDING_DIM)
        self.gru=nn.GRU(input_size=config.EMBEDDING_DIM,hidden_size=config.HIDDEN_SIZE,batch_first=True)
        self.linear=nn.Linear(in_features=config.HIDDEN_SIZE,out_features=vocab_size)
    def forward(self,x):
        embedding=self.embedding(x)
        output,_=self.gru(embedding)
        output_x=output[:,-1,:]
        output=self.linear(output_x)
        return output


if __name__ == '__main__':
    x=torch.randint(0,10,(4,5))
    model=InputMethodModel(vocab_size=100)
    output=model(x)
    print(output.shape)