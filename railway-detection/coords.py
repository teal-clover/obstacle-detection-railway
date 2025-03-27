"""
Stuff that helped me:
- https://github.com/ultralytics/ultralytics/issues/13802
- https://pyimagesearch.com/2021/10/06/opencv-contour-approximation/
- https://answers.opencv.org/question/175974/approxpolydp-force-number-of-vertice-and-get-heuristic/
"""

import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import shapely as sh
from datetime import datetime
from ultralytics import YOLO
from typing import List, Tuple


def get_current_timestamp() -> str:
    now = datetime.now()
    return f"{now.date()}-{now.hour}-{now.minute}-{now.second}"


def create_results_folder(timestamp: str) -> str:
    results_base_dir = "./results"
    if not os.path.exists(results_base_dir):
        os.makedirs(results_base_dir)
    results_dir = os.path.join(results_base_dir, timestamp)
    os.makedirs(results_dir)
    return results_dir


def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


def load_images() -> List[str]:
    return [
        "./images/railway0.jpg",
        "./images/railway1.jpg",
        "./images/railway2.jpeg",
        "./images/railway3.webp",
        "./images/railway4.jpeg",
        "./images/railway5.jpg",
        "./images/railway6.jpg",
        "./images/railway6-cropped.jpg",
        "./images/cows-railway.webp",
    ]


def predict_and_save_image(
    model: YOLO, image_path: str, results_dir: str
) -> Tuple[np.ndarray, np.ndarray]:
    results = model(image_path)
    plt.imshow(results[0].plot())
    plt.savefig(os.path.join(results_dir, "prediction.png"))
    return results


def create_binary_mask(
    image_path: str, results: Tuple[np.ndarray, np.ndarray]
) -> Tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(image_path)
    b_mask = np.zeros(img.shape, np.uint8)
    contour = results[0].masks.xy[0]
    ctr = np.array(contour).reshape((-1, 1, 2)).astype(np.int32)
    cv2.fillPoly(b_mask, [ctr], (255, 255, 255))
    return b_mask, contour


def save_contour_image(b_mask: np.ndarray, results_dir: str) -> None:
    plt.imshow(b_mask)
    plt.savefig(os.path.join(results_dir, "contour.png"))


def simplify_contours(
    contours: List[np.ndarray], epsilon: float = 0.01
) -> List[np.ndarray]:
    simplified_contours = []
    for contour in contours:
        approx = cv2.approxPolyDP(contour, epsilon * cv2.arcLength(contour, True), True)
        simplified_contours.append(approx)
    return simplified_contours


def save_simplified_contour_image(
    b_mask: np.ndarray, simplified_contour: np.ndarray, results_dir: str
) -> None:
    ctr = np.array(simplified_contour).reshape((-1, 1, 2)).astype(np.int32)
    cv2.fillPoly(b_mask, [ctr], (255, 255, 255))
    plt.imshow(b_mask)
    plt.savefig(os.path.join(results_dir, "contour-simplified.png"))


def draw_detected_object(b_mask: np.ndarray, detected_object: List[List[int]]) -> None:
    ctr = np.array(detected_object).reshape((-1, 1, 2)).astype(np.int32)
    cv2.fillPoly(b_mask, [ctr], (255, 255, 255))
    plt.imshow(b_mask)


def draw_detected_object_with_color(
    b_mask: np.ndarray, detected_object: List[List[int]], color: Tuple[int, int, int]
) -> None:
    ctr = np.array(detected_object).reshape((-1, 1, 2)).astype(np.int32)
    cv2.fillPoly(b_mask, [ctr], color)
    plt.imshow(b_mask)


def check_intersection(
    simplified_contour: np.ndarray,
    detected_object: List[List[int]],
    detected_object2: List[List[int]],
) -> Tuple[bool, bool]:
    sc = np.array(simplified_contour).reshape((-1, 2)).astype(np.int32)
    rails = sh.Polygon(sc)
    dt_obj = sh.Polygon(detected_object)
    dt_obj2 = sh.Polygon(detected_object2)
    return dt_obj.intersects(rails), dt_obj2.intersects(rails)


def main() -> None:
    timestamp = get_current_timestamp()
    results_dir = create_results_folder(timestamp)
    model = load_model("./models/best.pt")
    images = load_images()
    image_path = images[3]

    results = predict_and_save_image(model, image_path, results_dir)
    b_mask, contour = create_binary_mask(image_path, results)
    save_contour_image(b_mask, results_dir)

    simplified_contour = simplify_contours([contour])[0]
    save_simplified_contour_image(b_mask, simplified_contour, results_dir)

    detected_object = [[100, 100], [500, 100], [500, 500], [100, 500]]
    draw_detected_object(b_mask, detected_object)

    detected_object2 = [[1500, 400], [2000, 400], [2000, 600], [1500, 600]]
    draw_detected_object_with_color(b_mask, detected_object2, (0, 255, 255))

    intersects, intersects2 = check_intersection(
        simplified_contour, detected_object, detected_object2
    )
    print(f"Intersection with detected_object: {intersects}")
    print(f"Intersection with detected_object2: {intersects2}")


if __name__ == "__main__":
    main()
