from pathlib import Path

import cv2 as cv
import numpy as np
from ultralytics import YOLO

video = Path("/home/charcoal/Videos/video.webm")
model = YOLO("yolo11n.pt")
print(video.resolve())
capture = cv.VideoCapture(cv.samples.findFileOrKeep(str(video.resolve())))
if not capture.isOpened():
    print("Unable to open: " + video)
    exit(0)


def draw_polygons_for_masks(
    frame, result, color_func=lambda x: (255, 255, 255), conf_threshold=0.4
):
    """
    Draw polygons for each mask in the YOLO result on the frame.

    Args:
        frame (np.ndarray): Image/frame to draw on
        result (ultralytics.yolo.engine.results.Results): YOLO result object
        color_func (callable): Function to generate color from class ID
        conf_threshold (float): Confidence threshold to filter detections
    """
    masks = getattr(result, "masks", None)
    if masks is None or masks.data is None:
        return  # No masks to draw

    boxes = result.boxes

    for i, box in enumerate(boxes):
        if box.conf[0] < conf_threshold:
            continue

        cls_id = int(box.cls[0])
        color = color_func(cls_id)

        if hasattr(masks, "xy") and masks.xy is not None and len(masks.xy) > i:
            # masks.xy[i] is a list of polygons (usually one polygon per mask)
            for polygon in masks.xy[i]:
                pts = np.array(polygon, dtype=np.int32)
                # Draw filled polygon with transparency
                overlay = frame.copy()
                cv.fillPoly(overlay, [pts], color)
                alpha = 0.4
                cv.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                # Draw polygon outline
                cv.polylines(frame, [pts], isClosed=True, color=color, thickness=2)


def draw_polygons_for_boxes(frame, result, color=(0, 255, 255), conf_threshold=0.4):
    """
    Draw polygons (boxes) for each bounding box in the YOLO result on the frame.

    Args:
        frame (np.ndarray): Image/frame to draw on
        result (ultralytics.yolo.engine.results.Results): YOLO result object
        color_func (callable): Function to generate color from class ID
        conf_threshold (float): Confidence threshold to filter detections
    """
    class_names = result.names
    boxes = result.boxes

    for box in boxes:
        # if box.conf[0] < conf_threshold:
        #     continue

        cls_id = int(box.cls[0])
        label = class_names[cls_id]
        confidence = box.conf[0].item()

        x1, y1, x2, y2 = box.xyxy[0].numpy()
        pts = np.array(
            [
                [int(x1), int(y1)],
                [int(x2), int(y1)],
                [int(x2), int(y2)],
                [int(x1), int(y2)],
            ]
        )

        # Draw polygon outline
        cv.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

        # Draw label background and text
        top_left = (pts[0][0], pts[0][1])
        text = f"{label} {confidence:.2f}"
        (text_width, text_height), baseline = cv.getTextSize(
            text, cv.FONT_HERSHEY_SIMPLEX, 0.7, 2
        )
        cv.rectangle(
            frame,
            (top_left[0], top_left[1] - text_height - baseline - 5),
            (top_left[0] + text_width, top_left[1]),
            color,
            thickness=-1,
        )
        cv.putText(
            frame,
            text,
            (top_left[0], top_left[1] - 5),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
    return frame


if __name__ == "__main__":
    while True:
        ret, frame = capture.read()
        if frame is None:
            break
        result = model(frame)
        breakpoint()
        fgMask = draw_polygons_for_boxes(frame, result[0])

        cv.rectangle(frame, (10, 2), (100, 20), (255, 255, 255), -1)
        cv.putText(
            frame,
            str(capture.get(cv.CAP_PROP_POS_FRAMES)),
            (15, 15),
            cv.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
        )

        # cv.imshow('Frame', frame)
        cv.imshow("FG Mask", fgMask)

        keyboard = cv.waitKey(30)
        if keyboard == "q" or keyboard == 27:
            break
