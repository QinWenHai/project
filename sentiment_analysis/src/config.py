from pathlib import Path

path=Path(__file__).parent.parent
DATA_PRO=path/'data/processed'
DATA_RAW=path/'data/raw'
MODELS=path/'models'
LOGS=path/'logs'
Pretrained=path/'pretrained'
MAX_LENGTH=128
BATCH_SIZE=16
LEARNING_RATE=1e-5
EPOCHS=1