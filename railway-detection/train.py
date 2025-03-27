import matplotlib.pyplot as plt

from ultralytics import YOLO
from commons import create_results_folder

# Configuration Section
ASSETS_PATH = "/home/user/detection/railway-detection/assets"
DATASET_NAME = "rail2-nltco"
TRAIN_NAME = f"mar12-{DATASET_NAME}||"
MODEL_PATH = "yolo11n-seg.pt"

DATA_PATH = f"{ASSETS_PATH}/datasets/{DATASET_NAME}-dataset/data.yaml"
TRAINING_PATH = f"{ASSETS_PATH}/training"
PATH_TO_LAST_MODEL = f"{TRAINING_PATH}/{TRAIN_NAME}/weights/last.pt"

MODELS_PATH = "/home/user/detection/railway-detection/assets/models"
TRAINED_MODEL_PATH = f"{MODELS_PATH}/best.pt"

RESULTS_PATH = "./results"

# Load Models
MODEL = YOLO(MODEL_PATH)  # Load an official model
TRAINED_MODEL = YOLO(TRAINED_MODEL_PATH)


def main():
    """Main function to execute the training and evaluation process."""
    # Example usage
    # results = resume_training(MODEL)
    evaluate_model(TRAINED_MODEL)


def train_model(
    model: YOLO,
    dataset_path: str = DATA_PATH,
    training_path: str = TRAINING_PATH,
    name: str = TRAIN_NAME,
):
    """
    Train the YOLO model with the specified dataset and training parameters.

    Args:
        model (YOLO): The YOLO model to train.
        dataset_path (str): Path to the dataset.
        training_path (str): Path to save the training results.
        name (str): Name of the training run.

    Returns:
        results: Training results.
    """
    results = model.train(
        data=dataset_path,
        project=training_path,
        name=name,
        batch=32,
        time=1,
        freeze=5,
        save_period=2,
        deterministic=False,
    )
    return results


def resume_training(
    model: YOLO,
    dataset_path: str = DATA_PATH,
    training_path: str = TRAINING_PATH,
    name: str = TRAIN_NAME,
):
    """
    Resume training of the YOLO model from a specified checkpoint.

    Args:
        path_to_model (str): Path to the model checkpoint.
        dataset_path (str): Path to the dataset.
        training_path (str): Path to save the training results.
        name (str): Name of the training run.

    Returns:
        results: Training results.
    """
    results = model.train(
        data=dataset_path,
        project=training_path,
        name=name,
        batch=32,
        time=1,
        freeze=5,
        save_period=2,
        deterministic=False,
    )
    return results


def evaluate_model(model: YOLO = TRAINED_MODEL):
    """
    Evaluate the trained YOLO model on a set of images.

    Args:
        model (YOLO): The trained YOLO model to evaluate.
    """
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


if __name__ == "__main__":
    main()
