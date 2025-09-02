"""
RAWPED dataset to yolo format converter.

Description:
    RAWPED dataset is stored in next format:
        - Folder for annotations
            - Annotation for specific image (frame)
        - Folder for images
            - Image (frame)

    YOLO dataset format:
        - data.yaml
        - images
            - train
            - val
            - test
        - labels
            - train
            - val
            - test
Task:
    - [X] Retrieve annotations/images paths
    - [X] Split labels in train / val / test - 80 / 15/ 5
    - [X] Write images and labels in specific location
    - [X] Shuffle label files
Note:
    - For some labels, images seem to lack
"""

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("rawped_to_yolo")
logging.basicConfig(
    filename="rawped_to_yolo.log", encoding="utf-8", level=logging.DEBUG
)

ORIGINAL_PATH = Path("./assets/rawped-origin/train/annotations")

PATH = Path("./assets/rawped")
IMAGES_PATH: Path = PATH / "images"
LABELS_PATH: Path = PATH / "labels"
TRAIN = "train"
VALIDATION = "val"
TEST = "test"


@dataclass
class Dataset:
    train: list
    validation: list
    test: list


def create_subset(type: str, data: np.ndarray[tuple[str, str]]):
    labels_train_path = LABELS_PATH / type
    images_train_path = IMAGES_PATH / type
    if not labels_train_path.exists():
        labels_train_path.mkdir()
    if not images_train_path.exists():
        images_train_path.mkdir()
    for element in data:
        label_path_list = Path(element[0]).parts
        image_path_list = Path(element[1]).parts
        print(label_path_list)
        label_path = (
            labels_train_path
            / f"{label_path_list[-3]}-{label_path_list[-2]}-{label_path_list[-1]}"
        )
        image_path = (
            images_train_path
            / f"{image_path_list[-3]}-{image_path_list[-2]}-{image_path_list[-1]}"
        )
        if not label_path.exists():
            shutil.copy(element[0], label_path)
        if not image_path.exists():
            shutil.copy(element[1], image_path)
        with open(label_path, "r") as f:
            lines = f.readlines()
            lines = filter(lambda line: line[0] != "%", lines)
            lines = map(lambda line: line.replace("person", "0"), lines)

            def transform_coords(line: str, image_path: Path) -> str:
                coords = line.split(" ")
                x = float(coords[1])
                y = float(coords[2])
                width = float(coords[3])
                height = float(coords[4])
                img: np.ndarray = cv2.imread(image_path)
                full_height = img.shape[0]
                full_width = img.shape[1]
                center_x = (x + (x + width)) / 2
                center_y = (y + (y + height)) / 2
                final_x = center_x / full_width
                final_y = center_y / full_height
                final_width = width / full_width
                final_height = height / full_height
                if (
                    not 0 <= final_x <= 1
                    or not 0 <= final_y <= 1
                    or final_x + (final_width / 2) > 1
                    or final_y + (final_height / 2) > 1
                    or final_x - (final_width / 2) < 0
                    or final_y - (final_height / 2) < 0
                ):
                    logger.warning(
                        f"Wrong annotation points for next image: {image_path}"
                    )
                    return ""
                return f"{coords[0]} {final_x} {final_y} {final_width} {final_height}\n"

            lines = map(lambda line: transform_coords(line, image_path), lines)
        with open(label_path, "w") as f:
            f.writelines(list(lines))


# def split_dataset(labels_and_images: list[list, list]) -> Dataset:
#     pass

if __name__ == "__main__":
    annotations: list[os.DirEntry] = []
    annotations_contents = []
    annotation_paths: list[str] = []
    with os.scandir(ORIGINAL_PATH) as annotations_path:
        # TODO: wtf v000, v001, ... means in datasets?
        for set_path in annotations_path:
            with os.scandir(set_path) as set_folder:
                for v_folder in set_folder:
                    with os.scandir(v_folder) as annotations_path:
                        for annotation in annotations_path:
                            if Path(
                                annotation.path.replace(
                                    "annotations", "images"
                                ).replace("txt", "jpg")
                            ).exists():
                                annotation_paths.append(annotation.path)
                                annotations.append(annotation)

    # for path in annotation_paths:
    #     print(path.path)
    image_paths = (
        annotation_path.replace("annotations", "images").replace("txt", "jpg")
        for annotation_path in annotation_paths
    )
    data: list[tuple[str, str]] = list(zip(annotation_paths, image_paths))

    # class_names = set()
    # for annotation in annotations:
    #     with open(annotation.path) as file:
    #         lines = file.readlines()
    #     lines = filter(lambda line: line[0] != "%", lines)
    #     for line in lines:
    #         class_name = line.split(" ")[0]
    #         if class_name:
    #             class_names.add(class_name)
    np.random.shuffle(data)

    train: np.ndarray[tuple[str, str]]
    val: np.ndarray[tuple[str, str]]
    test: np.ndarray[tuple[str, str]]
    train, val, test = np.split(
        data, [int(len(data) * 0.8), int(len(data) * 0.8) + int(len(data) * 0.15)]
    )
    print(len(data) * 0.15)
    assert len(train), "0 images in train"
    assert len(val), "0 images in val"
    assert len(test), "0 images in test"
    if not PATH.exists():
        PATH.mkdir()
    if not LABELS_PATH.exists():
        LABELS_PATH.mkdir()
    if not IMAGES_PATH.exists():
        IMAGES_PATH.mkdir()
    element: tuple[str, str]

    create_subset("test", test)
    create_subset("val", val)
    create_subset("train", train)
    # print(class_names) # bruh, here is only one class "person" 0

    # collect_labels()
