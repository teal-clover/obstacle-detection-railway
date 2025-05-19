# %% [markdown]
# Import and initialize variables.

# %%
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from clearml import Task
from commons import create_results_folder
from ultralytics import YOLO

# Configuration Section
DATASET_NAME = "rail2-nltco"
DATA_PATH = Path(f"./assets/datasets/{DATASET_NAME}/data.yaml")
TRAINING_PATH = Path("./assets/training")
TRAINED_MODEL_PATH = Path("./assets/models/best.pt")

# %% [markdown]
# Run this cell to train the model.

# %%
task = Task.init(
    project_name="Railway Detection", task_name=datetime.now().strftime("%Y-%m-%d-%H")
)
model_variant = "yolo11n-seg.pt"
task.set_parameter("model_variant", model_variant)

model = YOLO(model_variant)

args = dict(
    data=DATA_PATH.resolve(),
    project=TRAINING_PATH,
    name=DATASET_NAME,
    batch=0.9,
    # time=8,
    epochs=400,
    patience=0,
    # freeze=5,
    save_period=20,
    deterministic=True,
)

task.connect(args)

results = model.train(**args)

# task.upload_artifact(
#     name='results.csv',
#     artifact_object=Path("")
# )

# %% [markdown]
# Evaluate the model.

# %%
images = [
    "./assets/images/railway0.jpg",
    "./assets/images/railway1.jpg",
    "./assets/images/railway2.jpeg",
    "./assets/images/railway3.webp",
    "./assets/images/railway4.jpeg",
    "./assets/images/railway5.jpe",
    "./assets/images/railway6.jpg",
    "./assets/images/railway6-cropped.jpg",
    "./assets/images/cows-railway.webp",
]
results = model(images[2])  # Predict on an image
plt.imshow(results[0].plot())
results_folder = create_results_folder()
plt.savefig(results_folder + "/evaluation.png")
