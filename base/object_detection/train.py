import datetime
from pathlib import Path

from clearml import Task
from ultralytics import YOLO

ASSETS_PATH = Path("../../assets")
DATASET_NAME = "rawped"
TRAIN_NAME = "rawped"
MODEL_PATH = "yolo11n.pt"

DATA_PATH = ASSETS_PATH / "datasets" / DATASET_NAME / "data.yml"
TRAINING_PATH = ASSETS_PATH / "training"

# Load Models

t = datetime.datetime.now()
task = Task.init(project_name="Object Detection", task_name=t.strftime("%H/%m/%d/%Y"))

model_variant = "yolo11s"

task.set_parameter("model_variant", model_variant)

model = YOLO(f"{model_variant}.pt")

args = dict(
    data=DATA_PATH.resolve(),
    name=TRAIN_NAME,
    batch=0.9,
    epochs=300,
    freeze=15,
    save_period=10,
    deterministic=False,
)

task.connect(args)

results = model.train(**args)
