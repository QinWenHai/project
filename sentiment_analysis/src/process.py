from datasets import load_dataset,ClassLabel
import config
from transformers import AutoTokenizer

def process():
    print('开始处理数据...')
    #1.加载数据
    dataset=load_dataset('csv',data_files=str(config.DATA_RAW/'online_shopping_10_cats.csv'))['train']
    #2.删除列
    dataset=dataset.remove_columns(['cat'])
    #3.过滤行
    dataset=dataset.filter(lambda x:x['review'] is not None)
    #4.划分数据集
    dataset=dataset.cast_column('label',ClassLabel(names=['negative','positive']))
    dataset_dict=dataset.train_test_split(test_size=0.2,stratify_by_column='label')
    #5.创建tokenizer
    tokenizer=AutoTokenizer.from_pretrained('bert-base-chinese')
    #6.构建数据集
    def batch_encode(batch):
        inputs=tokenizer(batch['review'],padding='max_length',truncation=True,max_length=config.MAX_LENGTH)
        inputs['labels']=batch['label']
        return inputs
    dataset_dict=dataset_dict.map(batch_encode,batched=True,remove_columns=['review','label'])
    #7.保存数据集
    dataset_dict.save_to_disk(config.DATA_PRO)
    print('数据处理完成！')
if __name__ == '__main__':
    process()