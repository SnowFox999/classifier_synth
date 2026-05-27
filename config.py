# config.py

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "BCN_clean/" 

METADATA_DIR = PROJECT_ROOT

SYNTH_BASE_DIR = PROJECT_ROOT /"synthetic_dataset/nv_balanced_run")

SYNTH_FRACTION = 1.0

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 100
N_FOLDS = 5

LR = 1e-5
WEIGHT_DECAY = 1e-4
DROPOUT = 0.4

UNFREEZE = 20

PATIENCE = 10
NUM_WORKERS = 4

SEED = 42

TEST_SIZE = 0.20
VAL_SIZE = 0.20

RUN_NAME = "nv_balanced"



