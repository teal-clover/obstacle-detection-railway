from pathlib import Path

import cv2 as cv
from ultralytics import YOLO

from framework import process

assets_path = Path("../../assets/")
seg_path = assets_path / "models/seg-custom.onnx"
obstacle_path = assets_path / "models/obs-custom.onnx"
image_path = assets_path / "images" / "demo.png"
segmentation_model = YOLO(seg_path.resolve(), task="segment")
obstacle_model = YOLO(obstacle_path.resolve(), task="detect")

video_path = Path("../../assets/videos/mini-video.mp4")
cap = cv.VideoCapture(str(video_path))
width = cap.get(cv.CAP_PROP_FRAME_WIDTH)  # float `width`
height = cap.get(cv.CAP_PROP_FRAME_HEIGHT)  # float `height`
# Define the codec and create VideoWriter object
fourcc = cv.VideoWriter.fourcc(*"XVID")
out = cv.VideoWriter("test-video.avi", fourcc, 20.0, (width, height))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    # frame = cv.flip(frame, 0)
    frame = process(frame, segmentation_model, obstacle_model)

    # write the flipped frame
    out.write(frame)

    # cv.imshow('frame', frame)

# Release everything if job is finished
cap.release()
out.release()
cv.destroyAllWindows()
