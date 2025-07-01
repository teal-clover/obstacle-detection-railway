import itertools
import math
from datetime import datetime
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import numpy.typing as npt
import shapely as sh
from matplotlib import pyplot as plt
from ultralytics import YOLO

dt = datetime.now()
folder_name = (
    str(dt.year)
    + ":"
    + str(dt.month)
    + ":"
    + str(dt.day)
    + ":"
    + str(dt.hour)
    + ":"
    + str(dt.minute)
    + ":"
    + str(dt.second)
    + ":"
    + str(dt.microsecond)
)


def log(image: npt.NDArray, name: str, path: Path = Path("./logging")) -> None:
    folder_path = path / folder_name
    if not path.exists():
        path.mkdir()
    if not folder_path.exists():
        folder_path.mkdir()
    i = 1
    file_path = folder_path / (name + ".png")
    while file_path.exists():
        file_path = folder_path / (name + str(i) + ".png")
        i += 1
    else:
        cv2.imwrite(str(file_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


class Distance:
    def __init__(
        self,
        box_point: npt.NDArray[np.float32],
        rail_point1: npt.NDArray[np.float32],
        rail_point2: npt.NDArray[np.float32],
        distance: float = 0,
        ratio: float = 1,
    ):
        self.box_point = box_point
        if not distance:
            distance1 = math.sqrt(
                (box_point[0] - rail_point1[0]) ** 2
                + (box_point[1] - rail_point1[1]) ** 2
            )
            distance2 = math.sqrt(
                (box_point[0] - rail_point2[0]) ** 2
                + (box_point[1] - rail_point2[1]) ** 2
            )

            if distance1 < distance2:
                self.distance = distance1
                self.rail_point1 = rail_point1
                self.rail_point2 = rail_point2
            else:
                self.distance = distance2
                self.rail_point1 = rail_point2
                self.rail_point2 = rail_point1
        self.rail_width = math.sqrt(
            (rail_point2[0] - rail_point1[0]) ** 2
            + (rail_point2[1] - rail_point1[1]) ** 2
        )
        print(self.distance, self.rail_width, self.distance / self.rail_width < ratio)
        self.is_danger = self.distance / self.rail_width < ratio

    def __get__(self) -> float:
        return self.distance

    def __bool__(self) -> bool:
        return bool(self.is_danger)

    def draw_distance(self, image: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        height, width = image.shape[:2]
        thickness = int((height + width) / (2 * 150))
        thickness = thickness if thickness > 0 else 2
        image = image.copy()
        pt1 = tuple(self.box_point.astype(int))
        pt2 = tuple(self.rail_point2.astype(int))

        cv2.line(
            image,
            pt1,
            pt2,
            color=(0, 255, 0),
            thickness=thickness,
            lineType=cv2.LINE_4,
            shift=0,
        )

        pt1 = tuple(self.rail_point1.astype(int))
        pt2 = tuple(self.rail_point2.astype(int))
        cv2.line(
            image,
            pt1,
            pt2,
            color=(255, 0, 0),
            thickness=thickness,
            lineType=cv2.LINE_4,
            shift=0,
        )
        return image


def detect_obstacles(model: YOLO, img: npt.NDArray) -> npt.NDArray[np.float32]:
    """
    Detects obstacles. Returns them as list of bounding boxes.
    x1, y1, x2, y2
    """
    detection = model.predict(img)[0]
    detection = detection.cpu().numpy()
    if detection.boxes:
        return np.array(detection.boxes.xyxy)
    return np.array([])


def detect_railway(
    model: YOLO, img: npt.NDArray, merge: bool = True
) -> list[npt.NDArray]:
    """
    Detects railway area. Returns a list of points that represents polygon area of railway.
    """
    detection = model.predict(img)[0]
    detection = detection.cpu()
    if not (detection.masks and detection.masks.xy):
        return []
    masks = detection.masks.xy
    if merge:
        length = len(masks)
        masks = merge_masks(masks)
        while length > len(masks):
            length = len(masks)
            masks = merge_masks(masks)
    return masks


def draw_masks_and_boxes(
    masks: list[npt.NDArray[np.int32]], boxes: npt.NDArray, image: npt.NDArray[np.int32]
) -> npt.NDArray:
    height, width = image.shape[:2]
    thickness = int((height + width) / (2 * 150))
    thickness = thickness if thickness > 0 else 2
    img = image.copy()
    overlay = img.copy()
    alpha = 0.4
    for mask in masks:
        mask = [
            mask.astype(np.int32)
        ]  # expects list of polygons # at some point transforms to the wrong type
        cv2.fillPoly(
            overlay,
            mask,
            color=(0, 255, 255),
            lineType=cv2.LINE_8,
            shift=0,
            offset=[0, 0],
        )
        # https://docs.opencv.org/3.4/d5/dc4/tutorial_adding_images.html
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        cv2.polylines(
            img, mask, color=(0, 150, 150), thickness=thickness, isClosed=True
        )

    for box in boxes:
        box = box.astype(np.int32)
        cv2.rectangle(img, box[:2], box[2:], color=(150, 0, 150), thickness=thickness)
    return img


def estimate_distance(
    mask: npt.NDArray,
    box_bottom_y: int,
    rail_gauge: float = 1.435,
    split: int = 500,
    constant: float = 3,
) -> float:
    """
    Estimates distance in m based on rail width.
    """
    min_y = box_bottom_y
    max_y = mask[:, 1].max()
    min_x = mask[:, 0].min()
    max_x = mask[:, 0].max()
    poly = sh.Polygon(mask)
    distances = []
    breakpoint()
    for y1, y2 in itertools.pairwise(np.linspace(max_y, min_y, split)):
        line = sh.LineString([[min_x, y1], [max_x, y1]])
        intersection = sh.intersection(poly, line)
        bounds = intersection.bounds
        width = math.sqrt((bounds[3] - bounds[1]) ** 2 + (bounds[2] - bounds[0]) ** 2)
        pixel_meter_ratio = rail_gauge / width * constant
        print(pixel_meter_ratio)
        if box_bottom_y >= y2:
            distances.append((y1 - box_bottom_y) * pixel_meter_ratio)
            break
        distances.append((y1 - y2) * pixel_meter_ratio)

    return sum(distances)


def draw_safety(
    image: npt.NDArray[np.float32], danger_label: str = "Danger!"
) -> npt.NDArray[np.float32]:
    height, width = image.shape[:2]
    thickness = int((height + width) / (2 * 150))
    thickness = thickness if thickness > 0 else 2
    image = image.copy()
    label = danger_label

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = thickness
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, font_scale, thickness
    )
    x1 = 0
    y1 = image.shape[0] - text_height - 2 * baseline
    x2 = text_width
    y2 = image.shape[0]
    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        color=(255, 50, 50),
        thickness=-1,
    )
    cv2.putText(
        image,
        label,
        (x1, y2 - baseline),
        fontFace=font,
        fontScale=font_scale,
        color=(255, 255, 255),
        thickness=thickness,
        # lineType=cv2.LINE_4,
    )
    return image


def find_closest_points(
    bottom_box_points: list[sh.Point], intersection: sh.Geometry
) -> Distance:
    """
    bottom_box_point is array of two points
    intersection_points is array with points in intersection
    """
    closest_box_point: sh.Point | None = None
    shortest_distance: float | None = None
    bounding = sh.bounds(intersection)
    intersection = sh.LineString([bounding[:2], bounding[2:]])
    for bottom_box_point in bottom_box_points:
        if closest_box_point is None and shortest_distance is None:
            closest_box_point = bottom_box_point
            shortest_distance = closest_box_point.distance(intersection)
        elif (
            closest_box_point is not None
            and shortest_distance is not None
            and (new_distance := bottom_box_point.distance(intersection))
            < shortest_distance
        ):
            closest_box_point = bottom_box_point
            shortest_distance = new_distance
    if not closest_box_point:
        raise Exception("Closest point was not found.")
    return Distance(
        np.array(closest_box_point.bounds[:2], dtype=np.float32),
        bounding[:2].astype(np.float32),
        bounding[2:].astype(np.float32),
    )


def calculate_distance(
    mask: npt.NDArray, box: npt.NDArray[np.int_], image_width: int
) -> tuple[Distance, float]:
    min_x, min_y, max_x, max_y = box

    bottom_box_points = [sh.Point([min_x, max_y]), sh.Point([max_x, max_y])]
    bottom_box_line = sh.LineString([[0, max_y], [image_width, max_y]])

    polygon = sh.LinearRing(mask)

    intersection = bottom_box_line.intersection(polygon)

    return find_closest_points(bottom_box_points, intersection), estimate_distance(
        mask, max_y
    )


def merge_masks(masks: list[npt.NDArray[np.int32]]) -> list[npt.NDArray]:
    result_masks: list[npt.NDArray[np.int32]] = []
    i = j = 0
    while i < len(masks):
        while j < len(masks):
            if i == j:
                j += 1
                continue
            poly1 = sh.Polygon(masks[i])
            poly2 = sh.Polygon(masks[j])
            intersection = sh.intersection(poly1, poly2).convex_hull
            if intersection.area > (poly1.area / 2) or intersection.area > (
                poly2.area / 2
            ):
                union_polygon: sh.Polygon = cast(
                    sh.Polygon, sh.union(poly1, poly2).convex_hull
                )
                union_coords = np.array(union_polygon.exterior.coords, dtype=np.int32)
                result_masks.append(union_coords[:-2])
                if i < j:
                    masks.pop(j)
                    masks.pop(i)
                elif j < i:
                    masks.pop(i)
                    masks.pop(j)
                    i -= 1
                else:
                    masks.pop(i)
                j = 0
                continue
            j += 1
        i += 1
    return masks + result_masks


def process(
    image: npt.NDArray,
    segmentation_model: YOLO,
    obstacle_model: YOLO,
) -> npt.NDArray:
    boxes = detect_obstacles(obstacle_model, image)
    masks = detect_railway(segmentation_model, image)
    for i in range(len(masks)):
        masks[i] = cv2.approxPolyDP(
            masks[i], 0.1 * cv2.arcLength(masks[i], closed=True), True
        )
        masks[i] = masks[i].squeeze()
    distances: list[tuple[Distance, float]] = []
    for box in boxes:
        for mask in masks:
            distances.append(calculate_distance(mask, box, image.shape[1]))

    img = draw_masks_and_boxes(masks, np.array(boxes), image)
    for distance in distances:
        img = distance[0].draw_distance(img)
    if any(distance[0] for distance in distances):
        img = draw_safety(img)
    print(max(distance[1] for distance in distances))
    return img


if __name__ == "__main__":
    assets_path = Path("../../../assets/")
    seg_path = assets_path / "models/seg-custom.pt"
    obstacle_path = assets_path / "models/obs-custom.pt"
    image_path = assets_path / "images" / "error.png"
    segmentation_model = YOLO(seg_path.resolve())
    obstacle_model = YOLO(obstacle_path.resolve())
    image = np.array(cv2.imread(str(image_path), flags=cv2.IMREAD_COLOR_RGB))

    result_image = process(image, segmentation_model, obstacle_model)
    plt.imshow(result_image)
    plt.show()
