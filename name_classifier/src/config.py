from pathlib import Path
import string
# 1.获取所有常用字符
ASC_LETT = string.ascii_letters + ' ,.；"'
# 2.获取常用字符串数量
LEN_ASC = len(ASC_LETT)
# 3.国家名和总类数
COUNTRY = ['Italian', 'English', 'Arabic', 'Spanish', 'Scottish', 'Irish', 'Chinese', 'Vietnamese', 'Japanese',
           'French', 'Greek', 'Dutch', 'Korean', 'Polish', 'Portuguese', 'Russian', 'Czech', 'German']
# 4.国家总类数
LEN_COUNTRY = len(COUNTRY)





path=Path(__file__).parent.parent
DATA_PRO=path/'data/processed'
DATA_RAW=path/'data/raw'
MODELS=path/'models'
LOGS=path/'logs'
BATCH_SIZE=64
HIDDEN_SIZE=256
LEARNING_RATE=1e-3
EPOCHS=100




