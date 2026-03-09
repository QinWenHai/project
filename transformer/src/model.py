import torch.nn as nn
import math
import torch
import torch.nn.functional as f
import copy


#todo: 定义Transformer
class Transformer(nn.Module):
    def __init__(self,encoder_vocab_size,
             decoder_vocab_size,
             d_model=256,
             dropout_p=0.1,
             max_len=128,
             encoder_n=2,
             head=4,
             hidden_dim=512,
             decoder_n=2,
             ch_padding_idx=0,
             en_padding_idx=0 ):
        """
        Transformer参数：
        :param encoder_vocab_size:  编码器词表大小
        :param decoder_vocab_size:  解码器词表大小
        :param d_model:             词嵌入维度
        :param dropout_p:           随机失活系数
        :param max_len:             最大句子长度
        :param encoder_n:           编码器层数
        :param head:                多头注意力数目
        :param hidden_dim:          前馈网络中间层维度
        :param decoder_n:           解码器层数
        """
        super().__init__()
        #1.基础组件
        self.encoder_embed=Embedding(encoder_vocab_size,d_model,ch_padding_idx)
        self.decoder_embed=Embedding(decoder_vocab_size,d_model,en_padding_idx)
        self.position_embed=PositionEmbedding(max_len,d_model,dropout_p)
        #2.编码器
        encoder_self_attend=MultiheadAttention(d_model,head)
        encoder_feed_forward=FeedForward(d_model,hidden_dim,dropout_p)
        encoder_layer=EncoderLayer(d_model,encoder_self_attend,encoder_feed_forward,dropout_p)
        self.encoder=Encoder(encoder_layer,encoder_n)
        #3.解码器
        decoder_self_attend=MultiheadAttention(d_model,head)
        decoder_cross_attend=MultiheadAttention(d_model,head)
        decoder_feed_forward=FeedForward(d_model,hidden_dim,dropout_p)
        decoder_layer=DecoderLayer(d_model,decoder_self_attend,decoder_cross_attend,decoder_feed_forward,dropout_p)
        self.decoder=Decoder(decoder_layer,decoder_n)
        #4.输出层
        self.output_layer=OutputLayer(d_model,decoder_vocab_size)

    def forward(self,src,target,src_mask=None,target_mask=None,memory_mask=None):
        #1.编码器部分
        embed_src=self.encoder_embed(src)
        position_src=self.position_embed(embed_src)
        encoder_output=self.encoder(position_src,src_mask)
        #2.解码器部分
        embed_tar=self.decoder_embed(target)
        position_tar=self.position_embed(embed_tar)
        decoder_output=self.decoder(position_tar,encoder_output,target_mask,memory_mask)
        return self.output_layer(decoder_output)
    def Encoder(self,src,src_mask=None):
        embed_src=self.encoder_embed(src)
        position_src=self.position_embed(embed_src)
        encoder_output=self.encoder(position_src,src_mask)
        return encoder_output
    def Decoder(self,target,src_output,target_mask=None,memory_mask=None):
        embed_tar=self.decoder_embed(target)
        position_tar=self.position_embed(embed_tar)
        decoder_output=self.decoder(position_tar,src_output,target_mask,memory_mask)
        decoder_output=self.output_layer(decoder_output)
        return decoder_output



def clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])


#todo 1.定义Embedding层
class Embedding(nn.Module):
    def __init__(self,vocab_size,d_model,padding_idx):
        super().__init__()
        self.vocab_size=vocab_size
        self.d_model=d_model
        self.embedding=nn.Embedding(vocab_size,d_model,padding_idx=padding_idx)
    def forward(self,x):
        embed=self.embedding(x)
        return embed*math.sqrt(self.d_model)

#todo 2.定义位置编码层
class PositionEmbedding(nn.Module):
    def __init__(self,max_len,d_model,dropout_p):
        super().__init__()
        self.dropout_p=nn.Dropout(dropout_p)
        pe=torch.zeros(max_len,d_model)
        pe_index=torch.arange(0,max_len).unsqueeze(1)
        div_term=torch.exp(torch.arange(0,d_model,2)*(-math.log(10000)/d_model))
        position=pe_index*div_term
        pe[:,0::2]=torch.sin(position)
        pe[:,1::2]=torch.cos(position)
        pe=pe.unsqueeze(0)
        self.register_buffer('pe',pe)
    def forward(self,x):
        x=x+self.pe[:,:x.shape[1]]
        return self.dropout_p(x)

#todo 3.定义自注意力机制计算公式代码
def attention(query,key,value,mask=None,dropout_p= None):
    dk=query.size(-1)
    score=torch.matmul(query,torch.transpose(key,-1,-2))/math.sqrt(dk)
    if mask is not None:
        score=score.masked_fill(mask==0,-1e9)
    attention_weight=f.softmax(score,dim=-1)
    if dropout_p is not None:
        attention_weight=dropout_p(attention_weight)
    return torch.matmul(attention_weight,value),attention_weight

#todo 4.定义多头注意力机制
class MultiheadAttention(nn.Module):
    def __init__(self,d_model,head):
        super().__init__()
        assert d_model%head==0
        self.d_k=d_model//head
        self.head=head
        self.linear=clones(module=nn.Linear(d_model,d_model),N=4)
    def forward(self,query,key,value,mask=None):
        batch=query.size(0)
        if mask is not None:
            if mask.dim()==2:
                mask=mask.unsqueeze(0)
            elif mask.dim()==3:
                mask=mask.unsqueeze(1)
        query,key,value=[model(x).view(batch,-1,self.head,self.d_k).transpose(1,2)
                         for model,x in zip(self.linear,(query,key,value))]
        self_attention,attention_weight=attention(query,key,value,mask)
        result=self_attention.transpose(1,2).contiguous().view(batch,-1,self.head*self.d_k)
        return self.linear[-1](result)

#todo 5.定义前馈全连接层
class FeedForward(nn.Module):
    def __init__(self,d_model,hidden_dim,dropout_p):
        super().__init__()
        self.linear1=nn.Linear(d_model,hidden_dim)
        self.linear2=nn.Linear(hidden_dim,d_model)
        self.dropout=nn.Dropout(p=dropout_p)
    def forward(self,x):
        return self.linear2(self.dropout(f.relu(self.linear1(x)) ))

#todo 6.定义规范化层
class LayerNorm(nn.Module):
    def __init__(self,d_model,eps=1e-6):
        super().__init__()
        self.a=nn.Parameter(torch.ones(d_model))
        self.b=nn.Parameter(torch.zeros(d_model))
        self.eps=eps
    def forward(self,x):
        x_mean=torch.mean(x,dim=-1,keepdim=True)
        x_std=torch.std(x,dim=-1,keepdim=True)
        return self.a*((x-x_mean)/(x_std+self.eps))+self.b


#todo 7.定义子层连接结构
class SubLayerConnection(nn.Module):
    def __init__(self,d_model,dropout_p):
        super().__init__()
        self.norm=LayerNorm(d_model)
        self.dropout=nn.Dropout(p=dropout_p)
    def forward(self,x,sublayer):
        return x+self.dropout(self.norm(sublayer(x)))

#todo 8.实现编码器层
class EncoderLayer(nn.Module):
    def __init__(self,d_model,encoder_self_attend,encoder_feed_forward,dropout_p):
        super().__init__()
        self.encoder_self_attend=encoder_self_attend
        self.encoder_feed_forward=encoder_feed_forward
        self.dropout=nn.Dropout(p=dropout_p)
        self.d_model=d_model
        self.sublayer=clones(module=SubLayerConnection(d_model,dropout_p),N=2)
    def forward(self,x,src_mask=None):
        x=self.sublayer[0](x,lambda z:self.encoder_self_attend(z,z,z,src_mask))
        x=self.sublayer[1](x,lambda z:self.encoder_feed_forward(z))
        return x

#todo 9.实现解码器层
class DecoderLayer(nn.Module):
    def __init__(self,d_model,decoder_self_attend,decoder_cross_attend,decoder_feed_forward,dropout_p):
        super().__init__()
        self.d_model=d_model
        self.decoder_self_attend=decoder_self_attend
        self.decoder_cross_attend=decoder_cross_attend
        self.decoder_feed_forward=decoder_feed_forward
        self.dropout=nn.Dropout(p=dropout_p)
        self.sublayer=clones(module=SubLayerConnection(d_model,dropout_p),N=3)
    def forward(self,x,memory,target_mask=None,memory_mask=None):
        x=self.sublayer[0](x,lambda z:self.decoder_self_attend(z,z,z,target_mask))
        x=self.sublayer[1](x,lambda z:self.decoder_cross_attend(z,memory,memory,memory_mask))
        x=self.sublayer[2](x,lambda z:self.decoder_feed_forward(z))
        return x

#todo 10.定义编码器
class Encoder(nn.Module):
    def __init__(self,encoder_layer,encoder_n):
        super().__init__()
        self.layers=clones(module=encoder_layer,N=encoder_n)
        self.norm=LayerNorm(d_model=encoder_layer.d_model)
    def forward(self,x,src_mask=None):
        for layer in self.layers:
            x=layer(x,src_mask)
        return self.norm(x)

#todo 11.定义解码器
class Decoder(nn.Module):
    def __init__(self,decoder_layer,decoder_n):
        super().__init__()
        self.layers=clones(module=decoder_layer,N=decoder_n)
        self.norm=LayerNorm(d_model=decoder_layer.d_model)
    def forward(self,x,memory,target_mask=None,memory_mask=None):
        for layer in self.layers:
            x=layer(x,memory,target_mask,memory_mask)
        return self.norm(x)

#todo 12.定义输出层
class OutputLayer(nn.Module):
    def __init__(self,d_model,vocab_size):
        super().__init__()
        self.d_model=d_model
        self.vocab_size=vocab_size
        self.linear=nn.Linear(d_model,vocab_size)
    def forward(self,x):
        x=self.linear(x)
        return x
















