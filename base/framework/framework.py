from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import shapely as sh
from torch import Tensor
from ultralytics import YOLO
from matplotlib import pyplot as plt
from shapely.ops import nearest_points


class Distance:
    def __init__(self, box_point: np.ndarray, rail_point1: np.ndarray, rail_point2: np.ndarray, ration: float=1):
        self.box_point = box_point
        distance1 = sh.distance(sh.Point(box_point),sh.Point(rail_point1))
        distance2 = sh.distance(sh.Point(box_point),sh.Point(rail_point2))
        if distance1 < distance2:
            self.distance = distance1
            self.rail_point1 = rail_point1
            self.rail_point2 = rail_point2
        else:
            self.distance = distance2
            self.rail_point1 = rail_point2
            self.rail_point2 = rail_point1
        self.rail_width = sh.distance(sh.Point(rail_point1), sh.Point(rail_point2))
        print(self.distance/self.rail_width)
        self.is_danger = self.distance/self.rail_width < ration
        print(self.is_danger)
    
    def __get__(self) -> float:
        return self.distance
    
    def __bool__(self) -> bool:
        return bool(self.is_danger)
    
    def draw_distance(self, image: np.ndarray) -> np.ndarray:
        image = image.copy()
        cv2.line(image, self.box_point.astype(np.int32), self.rail_point2.astype(np.int32), color=(0, 255, 0), thickness=10, lineType=cv2.LINE_4, shift=0)
        cv2.line(image, self.rail_point1.astype(np.int32), self.rail_point2.astype(np.int32), color=(255, 0, 0), thickness=10, lineType=cv2.LINE_4, shift=0)
        return image


def detect_obstacles(model: YOLO, img: np.ndarray) -> np.ndarray:
    '''
    Detects obstacles. Returns them as list of bounding boxes.
    x1, y1, x2, y2
    '''
    detection = model.predict(img)[0]
    detection = detection.cpu().numpy()
    if detection.boxes:
        return np.array(detection.boxes.xyxy)
    return np.array([])

def detect_railway(model: YOLO, img: np.ndarray) -> list[np.ndarray]:
    '''
    Detects railway area. Returns a list of points that represents polygon area of railway.
    '''
    detection = model.predict(img)[0]
    detection = detection.cpu()
    if detection.masks:
        return detection.masks.xy
    return []

def draw_masks_and_boxes(masks: list[np.ndarray], boxes: np.ndarray, image: np.ndarray) -> np.ndarray:
    img = image.copy()
    overlay = img.copy()
    alpha=0.4
    for mask in masks:
        mask = np.expand_dims(mask.astype(np.int32), axis=0) # expects list of polygons, it seems
        cv2.fillPoly(overlay, mask, color=(0, 255, 255)) # type: ignore
        # https://docs.opencv.org/3.4/d5/dc4/tutorial_adding_images.html
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
        cv2.polylines(img, mask, color=(0, 150, 150), thickness=5, isClosed=True) # type: ignore
    for box in boxes:
        box = box.astype(np.int32)
        cv2.rectangle(img, box[:2], box[2:], color=(150, 0, 150), thickness=5) # type: ignore
    return img


def draw_safety(image: np.ndarray) -> np.ndarray:
    image = image.copy()
    label = "Danger!"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 8
    thickness = 8
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, font_scale, thickness
    )
    x1 = 0
    y1 = image.shape[0] - text_height - 2*baseline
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



def find_closest_points(bottom_box_points: list[sh.Point], intersection: sh.Geometry) -> Distance:
    '''
    bottom_box_point is array of two points
    intersection_points is array with points in intersection
    '''
    closest_box_point: sh.Point
    shortest_distance: float
    for bottom_box_point in bottom_box_points:
        if not closest_box_point:
            closest_box_point = bottom_box_point
            shortest_distance = closest_box_point.distance(intersection)
        elif (new_distance:=closest_box_point.distance(intersection))<shortest_distance:
            closest_box_point = bottom_box_point
            shortest_distance = new_distance
    bounding = sh.bounds(intersection)
    return Distance(np.array(closest_box_point.bounds[:2], dtype=np.float32), bounding[:2],bounding[2:])

def calculate_distance(mask: np.ndarray, box: np.ndarray, image_width: int) -> Distance:
    min_x, min_y, max_x, max_y = box

    bottom_box_points = [sh.Point([min_x, max_y]), sh.Point([max_x, max_y])]
    bottom_box_line = sh.LineString([[0, max_y], [image_width, max_y]])

    polygon = sh.LinearRing(mask)

    intersection = bottom_box_line.intersection(polygon)
    
    closest_box_point = None
    for bottom_box_point in bottom_box_points:
        if not closest_box_point:
            closest_box_point = bottom_box_point
            shortest_distance = closest_box_point.distance(intersection)
        elif (new_distance:=bottom_box_point.distance(intersection))<shortest_distance:
            closest_box_point = bottom_box_point
            shortest_distance = new_distance
    bounding = sh.bounds(intersection)
    if not closest_box_point:
        raise Exception
    return Distance(np.array(closest_box_point.bounds[:2], dtype=np.float32),bounding[:2],bounding[2:])

if __name__ == "__main__":
    assets_path = Path("../../assets/")
    seg_path = assets_path / "models/seg-custom.pt"
    obstacle_path = assets_path / "models/obs-custom.pt"
    image_path = assets_path / "images" / "demo.png"

    image = cv2.imread(str(image_path), flags=cv2.IMREAD_COLOR_RGB)
    segmentation_model = YOLO(seg_path.resolve())
    obstacle_model = YOLO(obstacle_path.resolve())

    boxes = detect_obstacles(obstacle_model, image)
    masks = detect_railway(segmentation_model, image)
    
    distances: list[Distance] = []
    for box in boxes:
        for mask in masks:
            distances.append(calculate_distance(mask, box, image.shape[1]))

    img = draw_masks_and_boxes(masks, np.array(boxes), image)
    for distance in distances:
        img = distance.draw_distance(img)
    if any(distances):
        print("Danger!")
        img = draw_safety(img)
    plt.imshow(img)
    plt.show()

