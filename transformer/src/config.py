from pathlib import Path
path=Path(__file__).parent.parent

DATA_PRO=path/'data/processed'
DATA_RAW=path/'data/raw'
MODELS=path/'models'
LOGS=path/'logs'

LEARNING_RATE=1e-3
EPOCHS=100
BATCH_SIZE=128
MAX_LENGTH=60
