# %%
import os
from pathlib import Path

import comet_ml
from ultralytics import YOLO

COMET_API_KEY = os.environ.get("COMET_API_KEY")
COMET_OBJECT_DETECTION_PROJECT = os.environ.get("COMET_OBJECT_DETECTION_PROJECT")
comet_ml.login(project_name=COMET_OBJECT_DETECTION_PROJECT)

ASSETS_PATH = Path("./assets")
DATASET_NAME = "rawped"
TRAIN_NAME = "rawped"
MODEL_PATH = "yolo11n.pt"

DATA_PATH = ASSETS_PATH / "datasets" / DATASET_NAME / "data.yml"
TRAINING_PATH = ASSETS_PATH / "training"

# Load Models
model = YOLO(MODEL_PATH)  # Load an official model

# %%
results = model.train(
    data=DATA_PATH.resolve(),
    project=COMET_OBJECT_DETECTION_PROJECT,
    name=TRAIN_NAME,
    batch=0.9,
    time=1,
    freeze=15,
    save_period=2,
    deterministic=False,
)
print("======================")
print(results)
