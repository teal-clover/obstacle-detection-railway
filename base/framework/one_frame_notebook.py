# %% [markdown]
# # Importing all necessary libraries and setting up the paths.
# All required libraries for image processing, geometry, plotting, and machine learning are imported here.
# Paths to assets including images and pretrained segmentation and obstacle detection models are configured.
# The Ultralytics YOLO models are loaded for later use on the input image.
# %%
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
import ultralytics as ultra
from matplotlib import pyplot as plt
from shapely.ops import nearest_points

assets_path = Path("../../assets/framework/")
seg_path = assets_path / "models/seg.pt"
obstacle_path = assets_path / "models/obs.pt"
# obstacle_path = Path("yolo11n.pt")
image_path = assets_path / "rail1.jpg"

model_seg = ultra.YOLO(seg_path)
model_obs = ultra.YOLO(obstacle_path)

# %% [markdown]
# # Loading images and applying models to the image.
# The input image is loaded and processed by the segmentation and obstacle detection models.
# Obstacle bounding boxes are drawn on the image, and rail segments are highlighted with semi-transparent masks.
# These overlays visually distinguish detected objects and rails on the image.


# %%
img: np.ndarray = cv2.imread(str(image_path), flags=cv2.IMREAD_COLOR_RGB)  
rails = model_seg(img)[0]  # can contain a list of images, that's why index 0
obstacles = model_obs(img)[0]

masks: list[np.ndarray] = []
boxes: list[np.ndarray] = []

for box in obstacles.boxes:
    x1, y1, x2, y2 = box.xyxy[0].numpy()
    pts = np.array(
        [
            [int(x1), int(y1)],
            [int(x2), int(y1)],
            [int(x2), int(y2)],
            [int(x1), int(y2)],
        ]
    )
    cv2.polylines(img, [pts], isClosed=True, color=(255, 255, 0), thickness=5)
    boxes.append(pts)

for mask in rails.masks:
    pts = np.array(mask.xy, dtype=np.int32)
    overlay = img.copy()
    cv2.fillPoly(overlay, pts, color=(0, 255, 255))
    alpha = 0.4
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.polylines(img, [pts], isClosed=True, color=(0, 150, 150), thickness=5)
    masks.append(pts.squeeze())

plt.imshow(img)

# %% [markdown]
# # Calculating distances from obstacles to rails.
# A data class and functions are defined to compute the shortest distance from the bottom edge of each obstacle’s bounding box to the nearest rail polygon.
# Geometric operations using Shapely find intersections and nearest points between obstacle boundaries and rail masks.
# Distance lines and labels are prepared for visualization.

# %%
image_height, image_width = img.shape[:2]
image = img.copy()


@dataclass
class Line:
    points: list[tuple[int, int], tuple[int, int]]
    length: float


def get_closest_points(box: np.ndarray, mask: np.ndarray) -> tuple[Line, Line]:
    max_x, max_y = box.max(axis=0)
    min_x, _ = box.min(axis=0)
    bottom_box_segment = sh.LineString([[min_x, max_y], [max_x, max_y]])
    bottom_box_line = sh.LineString([[0, max_y], [image_width, max_y]])

    poly = sh.LinearRing(mask)
    intersection = bottom_box_line.intersection(poly)
    print(intersection)
    points = []
    if intersection.is_empty:
        return Line((None, None), (None, None), float("inf"))
    if intersection.geom_type == "Point":
        points = [intersection]
        intersection_points = [
            (int(intersection.xy[0]), int(intersection.xy[1])),
        ]
        length = 0
    elif intersection.geom_type == "MultiPoint":
        points = list(intersection.geoms)
        coords = intersection.geoms
        intersection_points = [
            (
                int(sh.Point(coords[0]).xy[0][0]),
                int(sh.Point(coords[0]).xy[1][0]),
            ),  # why xy[0][0] ?? bc x is (array('d', [2364.0])
            (int(sh.Point(coords[-1]).xy[0][0]), int(sh.Point(coords[-1]).xy[1][0])),
        ]
        intersection_line = sh.LineString(
            [
                (int(sh.Point(coords[0]).xy[0][0]), int(sh.Point(coords[0]).xy[1][0])),
                (
                    int(sh.Point(coords[-1]).xy[0][0]),
                    int(sh.Point(coords[-1]).xy[1][0]),
                ),
            ]
        )
        length = intersection_line.length
    elif intersection.geom_type == "LineString":
        coords = list(intersection.coords)
        points = [sh.Point(coords[0]), sh.Point(coords[-1])]
        intersection_points = [
            (int(sh.Point(coords[0]).xy[0][0]), int(sh.Point(coords[0]).xy[1])),
            (int(sh.Point(coords[-1]).xy[0][0]), int(sh.Point(coords[-1]).xy[1][0])),
        ]
        intersection_line = sh.LineString(
            [
                (int(sh.Point(coords[0]).xy[0][0]), int(sh.Point(coords[0]).xy[1][0])),
                (
                    int(sh.Point(coords[-1]).xy[0][0]),
                    int(sh.Point(coords[-1]).xy[1][0]),
                ),
            ]
        )
        length = intersection_line.length
    railway_line = Line(points=intersection_points, length=length)

    min_distance = float("inf")
    closest_segment_point = (None, None)
    closest_mask_point = (None, None)
    for point in points:
        seg_point, mask_point = nearest_points(bottom_box_segment, point)
        segment = sh.LineString([seg_point, mask_point])
        length = segment.length
        if length < min_distance:
            min_distance = length
            closest_segment_point = (int(seg_point.x), int(seg_point.y))
            closest_mask_point = (int(mask_point.x), int(mask_point.y))
            line = Line(
                points=[closest_segment_point, closest_mask_point],
                length=min_distance,
            )
    return (line, railway_line)


def draw_distance(line: Line, color=(0, 0, 255)) -> None:
    label = f"{line.length:.2f}"
    mid_x = int((line.points[0][0] + line.points[1][0]) / 2)
    mid_y = line.points[0][1]
    label_position = (mid_x, mid_y)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, font_scale, thickness
    )
    rect_x1 = label_position[0]
    rect_y1 = label_position[1] - text_height - baseline
    rect_x2 = label_position[0] + text_width
    rect_y2 = label_position[1] + baseline

    cv2.line(
        image,
        line.points[0],
        line.points[1],
        color=color,
        thickness=2,
    )
    cv2.rectangle(
        image,
        (rect_x1, rect_y1),
        (rect_x2, rect_y2),
        color=(255, 255, 255),
        thickness=-1,
    )
    cv2.putText(
        image,
        label,
        (rect_x1, rect_y2 - baseline),
        fontFace=font,
        fontScale=font_scale,
        color=(0, 0, 0),
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )


# %% [markdown]
# # Danger assessment and visualization.
# Distances between obstacles and rails are evaluated to determine potential danger based on a ratio threshold.
# If an obstacle is too close to the rail, a "Danger!" warning label is added on the image.
# The final annotated image displays all overlays, distance measurements, and warnings for clear scene interpretation.

# %%
is_danger: bool = False
for box in boxes:
    lines: list[Line] = []
    for mask in masks:
        closest_points, railway_line = get_closest_points(box, mask)
        print(closest_points.length, railway_line.length)
        danger_coeficient = closest_points.length / railway_line.length
        if danger_coeficient < 1:
            is_danger = True
        draw_distance(closest_points)
if is_danger:
    label = "Danger!"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 5
    thickness = 5
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, font_scale, thickness
    )
    label_position = (0, img.shape[0] - baseline)
    rect_x1 = label_position[0]
    rect_y1 = label_position[1] - text_height - baseline
    rect_x2 = label_position[0] + text_width
    rect_y2 = label_position[1] + baseline
    cv2.rectangle(
        image,
        (rect_x1, rect_y1),
        (rect_x2, rect_y2),
        color=(255, 100, 100),
        thickness=-1,
    )
    cv2.putText(
        image,
        label,
        (rect_x1, rect_y2 - baseline),
        fontFace=font,
        fontScale=font_scale,
        color=(255, 255, 255),
        thickness=thickness,
        lineType=cv2.LINE_AA,
    )

plt.imshow(image)
plt.axis("off")
plt.show()
