from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "UTSW-Glioma"

# Dataset
USE_PATIENTS = 362

# Train/Val/Test
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Reproducibility
SEED = 42

# Model
IN_CHANNELS = 4
NUM_CLASSES = 5

# Image Size (for training later)
IMG_SIZE = (128, 128, 128)

# Training
BATCH_SIZE = 1
NUM_WORKERS = 0
LEARNING_RATE = 5e-5
EPOCHS = 5

# Viewer
PATIENT_ID = "BT0001"
SLICE_INDEX = 80

