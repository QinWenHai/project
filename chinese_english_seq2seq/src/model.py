import torch.nn as nn
import config
import torch
class Attention(nn.Module):
    def forward(self,decoder_hidden,encoder_outputs):
        attention_score=torch.bmm(decoder_hidden,encoder_outputs.transpose(1,2))
        attention_weight=torch.softmax(attention_score,dim=-1)
        return torch.bmm(attention_weight,encoder_outputs)
class Encoder(nn.Module):
    def __init__(self,ch_vocab_size,ch_padding_idx):
        super().__init__()
        self.embedding=nn.Embedding(num_embeddings=ch_vocab_size,embedding_dim=config.EMBEDDING_DIM,padding_idx=ch_padding_idx)
        self.gru=nn.GRU(input_size=config.EMBEDDING_DIM,hidden_size=config.HIDDEN_SIZE,batch_first=True)
    def forward(self,x):
        embed=self.embedding(x)
        encoder_output,_=self.gru(embed)
        length=(x!=self.embedding.padding_idx).sum(dim=1)
        output=encoder_output[torch.arange(encoder_output.shape[0]),length-1,:]
        return encoder_output,output



class Decoder(nn.Module):
    def __init__(self,en_vocab_size,en_padding_idx):
        super().__init__()
        self.embedding=nn.Embedding(num_embeddings=en_vocab_size,embedding_dim=config.EMBEDDING_DIM,padding_idx=en_padding_idx)
        self.gru=nn.GRU(input_size=config.EMBEDDING_DIM,hidden_size=config.HIDDEN_SIZE,batch_first=True)
        self.attention=Attention()
        self.linear=nn.Linear(in_features=2*config.HIDDEN_SIZE,out_features=en_vocab_size)
    def forward(self,x,hidden_0,encoder_outputs):
        embed=self.embedding(x)
        outputs,hidden_n=self.gru(embed,hidden_0)
        #应用注意力机制
        context_vector=self.attention(outputs,encoder_outputs)
        #融合信息
        combined=torch.cat((context_vector,outputs),dim=-1)
        output=self.linear(combined)
        return output,hidden_n

class EncoderDecoder(nn.Module):
    def __init__(self,ch_vocab_size,en_vocab_size,ch_padding_idx,en_padding_idx):
        super().__init__()
        self.encoder=Encoder(ch_vocab_size=ch_vocab_size,ch_padding_idx=ch_padding_idx)
        self.decoder=Decoder(en_vocab_size=en_vocab_size,en_padding_idx=en_padding_idx)