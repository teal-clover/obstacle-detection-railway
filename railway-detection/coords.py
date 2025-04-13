# %% [markdown]
# Stuff that helped me:
# - https://github.com/ultralytics/ultralytics/issues/13802
# - https://pyimagesearch.com/2021/10/06/opencv-contour-approximation/
# - https://answers.opencv.org/question/175974/approxpolydp-force-number-of-vertice-and-get-heuristic/

# %% [markdown]
# Initialization
# %%
import os
import cv2
import matplotlib.pyplot as plt
import numpy as np
import shapely as sh

from commons import create_results_folder, get_current_timestamp
from ultralytics import YOLO
from typing import List, Tuple


ASSETS_PATH = "./assets"
MODELS_PATH = "./assets/models"
TRAINED_MODEL_PATH = f"{MODELS_PATH}/best.pt"
MIN_WIDHT = 100


class ModelUtils:
    @staticmethod
    def load_model(model_path: str = TRAINED_MODEL_PATH) -> YOLO:
        return YOLO(model_path)

    @staticmethod
    def predict_and_save_image(
        model: YOLO, image_path: str, results_dir: str, save: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        results = model(image_path)
        plt.imshow(results[0].plot())
        if save:
            plt.savefig(os.path.join(results_dir, "prediction.png"))
        else:
            plt.show()
        return results


class ImageUtils:
    @staticmethod
    def load_images() -> List[str]:
        return [
            "./assets/images/railway0.jpg",
            "./assets/images/railway1.jpg",
            "./assets/images/railway2.jpeg",
            "./assets/images/railway3.webp",
            "./assets/images/railway4.jpeg",
            "./assets/images/railway5.jpg",
            "./assets/images/railway6.jpg",
            "./assets/images/railway6-cropped.jpg",
            "./assets/images/cows-railway.webp",
        ]

    @staticmethod
    def create_binary_mask(
        image_path: str, results: Tuple[np.ndarray, np.ndarray]
    ) -> Tuple[np.ndarray, np.ndarray]:
        img = cv2.imread(image_path)
        b_mask = np.zeros(img.shape, np.uint8)
        contour = results[0].masks.xy[0]
        ctr = np.array(contour).reshape((-1, 1, 2)).astype(np.int32)
        cv2.fillPoly(b_mask, [ctr], (255, 255, 255))
        return b_mask, contour

    @staticmethod
    def save_contour_image(
        b_mask: np.ndarray, results_dir: str, save: bool = True
    ) -> None:
        plt.imshow(b_mask)
        if save:
            plt.savefig(os.path.join(results_dir, "contour.png"))
        else:
            plt.show()

    @staticmethod
    def draw_simplified_contour_image(
        b_mask: np.ndarray,
        simplified_contour: np.ndarray,
        results_dir: str,
        save: bool = True,
    ) -> np.ndarray:
        ctr = np.array(simplified_contour).reshape((-1, 1, 2)).astype(np.int32)
        cv2.fillPoly(b_mask, [ctr], 255)
        plt.imshow(b_mask)
        if save:
            plt.savefig(os.path.join(results_dir, "contour-simplified.png"))
        else:
            plt.show()
        return b_mask

    @staticmethod
    def imprint_polygon(image: np.ndarray, polygon: sh.Polygon) -> np.ndarray:
        """
        Algorithm:
        1. Create a mask of the same size as the image.
        2. Draw the polygon on the mask.
        3. Apply the mask to the image.

        returns:
            - imprinted image with the polygon.
        """
        mask = np.zeros(image.shape, np.uint8)
        cv2.fillPoly(
            mask,
            [np.array(polygon.exterior.coords, dtype=int).reshape((-1, 1, 2))],
            (255, 255, 255),
        )
        imprinted_image = cv2.bitwise_and(image, mask)
        return imprinted_image


class ContourUtils:
    @staticmethod
    def simplify_contours(
        contours: List[np.ndarray], epsilon: float = 0.01
    ) -> List[np.ndarray]:
        simplified_contours = []
        for contour in contours:
            approx = cv2.approxPolyDP(
                contour, epsilon * cv2.arcLength(contour, True), True
            )
            simplified_contours.append(approx)
        return simplified_contours

    @staticmethod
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


# %% [markdown]
# Prediction
# %%
# results_dir = create_results_folder(get_current_timestamp())
results_dir = None
model = YOLO(TRAINED_MODEL_PATH)
images = [
    "./assets/images/railway0.jpg",
    "./assets/images/railway1.jpg",
    "./assets/images/railway2.jpeg",
    "./assets/images/railway3.webp",
    "./assets/images/railway4.jpeg",
    "./assets/images/railway5.jpg",
    "./assets/images/railway6.jpg",
    "./assets/images/railway6-cropped.jpg",
    "./assets/images/cows-railway.webp",
]
image_path = images[2]
image = cv2.imread(image_path)
results = model(image)
plt.imshow(results[0].plot())
b_mask = np.zeros(image.shape, np.uint8)
contour = results[0].masks.xy[0]
ctr = np.array(contour).reshape((-1, 1, 2)).astype(np.int32)
polygon_image = cv2.fillPoly(b_mask, [ctr], (255, 255, 255))
# %% [markdown]
# Simplified
# Idk if i would need to do that or just use shapely with this more complext polygon.
# **ToDo:** Probably should benchmark with and without simplification
# %%
epsilon = 0.01
simplified_contour = cv2.approxPolyDP(
    contour, epsilon * cv2.arcLength(contour, True), True
)
ctr = np.array(simplified_contour).reshape((-1, 1, 2)).astype(np.int32)
drawn_simplified_contour = cv2.fillPoly(b_mask.copy(), [ctr], 255)
plt.imshow(drawn_simplified_contour)

# detected_object = [[100, 100], [500, 100], [500, 500], [100, 500]]
# draw_detected_object(b_mask, detected_object)

# detected_object2 = [[1500, 400], [2000, 400], [2000, 600], [1500, 600]]
# draw_detected_object_with_color(b_mask, detected_object2, (0, 255, 255))

# intersects, intersects2 = check_intersection(
#     simplified_contour, detected_object, detected_object2
# )
# print(f"Intersection with detected_object: {intersects}")
# print(f"Intersection with detected_object2: {intersects2}")
# assert np.all(
#     [value == 0 or value == 255 for value in polygon_mask.reshape((-1,))]
# ), (
#     "Ensure that polygon is white (255,255,255) and background is completely black (0,0,0)"
# )
# skeleton = skeletonize(polygon_mask.astype(np.bool))
# plt.imshow(skeleton.astype(np.int8))


# %% [markdown]
# ROI
# %%
simplified_contour = np.squeeze(simplified_contour)
x_max = np.max(simplified_contour[:, 0])
x_min = np.min(simplified_contour[:, 0])
y_max = np.max(simplified_contour[:, 1])
y_min = np.min(simplified_contour[:, 1])
max_width = x_max - x_min
count = int(y_max / max_width) if int(y_max / max_width) > 5 else 5
y = np.geomspace(y_max, y_min, num=count, dtype=float)
distances = np.array([y[i + 1] - y[i] for i in range(len(y) - 1)])
print(x_max, y_max)
points = []
# For each y value, find the intersection points with the polygon edges
polygon = sh.Polygon(simplified_contour)
for y_val in y:
    line = sh.LineString([(0, y_val), (x_max, y_val)])
    intersection = sh.intersection(line, polygon)
    if intersection.is_empty:
        continue
    points.append(intersection.coords)


# %% [markdown]
# Create bounding boxes based on the ROI points
# %%
boxes = []
for roi in points:
    if len(roi) == 1:
        # x1, y1 = rois[0][0]
        # x2, y2 = min(x1 + MIN_WIDHT, 2800), y1
        # width = MIN_WIDHT
        # problem when single dot is at the bottom of the screen
        # see image 3
        continue
    else:
        x1, y1 = roi[0]
        x2, y2 = roi[-1]
        width = abs(x2 - x1)
    assert x1 <= x2, f"x1 {x1}, x2 {x2}"
    assert y1 == y2
    width = abs(x2 - x1)
    height = width // 2
    box = sh.box(x1, min(y1 + height, image.shape[1]), x2, max(y2 - height, 0))
    boxes.append(box)
# %% [markdown]
# Draw boxex

# %%
for polygon in boxes[:]:
    print(polygon)
    plt.imshow(ImageUtils.imprint_polygon(image.copy(), polygon))
    plt.show()

# %% [markdown]
# Crop the image based on the bounding boxes
# %%
img = cv2.imread(image_path)
cropped_images = []
for box in boxes:
    y1, x1, y2, x2 = (
        box.bounds
    )  # Had a very painful bug here, idk why axes are reversed here
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    print(x1, x2)
    print(y1, y2)
    print(img.shape)
    cropped_image = img[x1:x2, y1:y2]
    print(img.shape)
    print()
    plt.imshow(cropped_image)
    plt.show()
    # print(cropped_image)
    # if not len(cropped_image):
    #     # breakpoint()
    #     pass
    cropped_images.append(cropped_image)
