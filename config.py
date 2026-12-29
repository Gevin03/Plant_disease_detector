"""All project settings in one place."""

from pathlib import Path

import torch

# Folders
PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR.parent / "PlantVillage"
MODELS_DIR = PROJECT_DIR / "models"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
SAMPLES_DIR = PROJECT_DIR / "samples"

# Images
IMAGE_SIZE = 224
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

# Training
SEED = 42
BATCH_SIZE = 32
NUM_WORKERS = 2
EPOCHS = {"baseline": 8, "efficientnet": 5}
LEARNING_RATE = {"baseline": 2e-3, "efficientnet": 5e-4}

# Web app
APP_MODEL = "efficientnet"
MODEL_NAMES = {"efficientnet": "EfficientNet-B0", "baseline": "Baseline CNN"}
LOW_CONFIDENCE = 0.70

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
