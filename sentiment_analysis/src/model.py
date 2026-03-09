from transformers import AutoModel
import torch.nn as nn
import config
class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert=AutoModel.from_pretrained('bert-base-chinese')
        self.linear=nn.Linear(self.bert.config.hidden_size,1)
    def forward(self,input_ids,token_type_ids,attention_mask):
        bert_output=self.bert(input_ids=input_ids,
                              token_type_ids=token_type_ids,
                              attention_mask=attention_mask)
        last_hidden_state=bert_output.last_hidden_state
        cls_hidden_state=last_hidden_state[:,0,:]
        output=self.linear(cls_hidden_state).squeeze(-1)
        return output