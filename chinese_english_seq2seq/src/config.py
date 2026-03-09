from pathlib import Path
path=Path(__file__).parent.parent
DATA_PRO=path/'data/processed'
DATA_RAW=path/'data/raw'
MODELS=path/'models'
LOGS=path/'logs'
BATCH_SIZE=64
EMBEDDING_DIM=256
HIDDEN_SIZE=512
LEARNING_RATE=2e-4
EPOCHS=60
MAX_LENGTH=128
