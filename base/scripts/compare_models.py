import argparse
from pathlib import Path

from ultralytics import YOLO

parser = argparse.ArgumentParser(
    prog="Script Compare Models",
    description="Compare two YOLO models.",
    epilog="Results were saved in scripts folder.",
)

parser.add_argument("-m1", "--first_model")
parser.add_argument("-m2", "--second_model")
parser.add_argument("-d", "--data")

args = parser.parse_args()

first_model_path = Path(args.first_model)
second_model_path = Path(args.second_model)
# print(args.data)
first_model = YOLO(first_model_path)
second_model = YOLO(second_model_path)

project_path = Path("./assets/validation_runs")
first_model.val(
    data=args.data,
    name=first_model_path.name,
    project=project_path.resolve(),
    split="test",
)
second_model.val(
    data=args.data,
    name=second_model_path.name,
    project=project_path.resolve(),
    split="test",
)
