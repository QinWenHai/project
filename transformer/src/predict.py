import torch
from tokenizer import ChineseTokenizer,EnglishTokenizer
import config
from model import Transformer


def predict_batch(device, model, english_tokenizer, result):
    model.eval()
    with torch.no_grad():
        #编码
        src_mask=(result[0].unsqueeze(0)==english_tokenizer.pad_token_index)
        memory_mask=src_mask
        encoder_output=model.Encoder(result,src_mask=src_mask)
        #解码
        #初始输入
        batch=result.shape[0]
        decoder_input=torch.full([batch,1],english_tokenizer.sos_token_index).to(device)
        #记录每个样本是否生成结束符
        is_end=torch.full([batch],False,device=device)
        #自回归生成
        #预测结果缓存
        predicts=[]
        for i in range(config.MAX_LENGTH):
            #解码
            decoder_outputs=model.Decoder(decoder_input,encoder_output,target_mask=None,memory_mask=memory_mask)
            #保存预测结果
            next_token_index=torch.argmax(decoder_outputs[:,-1, :],dim=-1,keepdim=True)
            predicts.append(next_token_index)
            #更新输入
            decoder_input=torch.cat([decoder_input,next_token_index],dim=-1)
            #判断是否应该结束
            is_end|=next_token_index.squeeze(1)==english_tokenizer.eos_token_index
            if is_end.all():
                break
        #处理预测结果
        predict_tensor=torch.cat(predicts,dim=1)
        predict_list=predict_tensor.tolist()
        for i ,sentence in enumerate(predict_list):
            if english_tokenizer.eos_token_index in sentence:
                eos_pos=sentence.index(english_tokenizer.eos_token_index)
                predict_list[i]=sentence[:eos_pos]
        return predict_list





def predict(text, model, device, chinese_tokenizer, english_tokenizer):
    #1.处理输入
    inputs=chinese_tokenizer.encoder(text)
    result=torch.tensor([inputs],dtype=torch.long).to(device)
    #2.预测逻辑
    word=predict_batch(device, model, english_tokenizer,result)
    return english_tokenizer.decoder(word[0])

def main():
    #1.确定设备
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    #2.加载分词器
    chinese_tokenizer=ChineseTokenizer.from_vocab(config.MODELS/'chinese.txt')
    english_tokenizer=EnglishTokenizer.from_vocab(config.MODELS/'english.txt')
    #3.加载模型
    model=Transformer(encoder_vocab_size=chinese_tokenizer.vocab_size,
                      decoder_vocab_size=english_tokenizer.vocab_size,ch_padding_idx=english_tokenizer.pad_token_index,
                      en_padding_idx=english_tokenizer.pad_token_index).to(device)
    model.load_state_dict(torch.load(config.MODELS/'translate_model.pth'))
    print('欢迎使用中英翻译器')
    print('请输入中文: (输入Q或q退出系统)')
    while True:
        inputs=input('中文:')
        if inputs in ['Q','q']:
            print('感谢使用')
            break
        if inputs.strip()=='':
            continue
        output=predict(inputs, model, device, chinese_tokenizer, english_tokenizer)
        print(f'english:{output}')


if __name__ == '__main__':
    main()