from pathlib import Path

import cv2
from ultralytics import YOLO

from framework import process

assets_path = Path("../../assets/")
seg_path = assets_path / "models/seg-custom.onnx"
obstacle_path = assets_path / "models/obs-custom.onnx"
image_path = assets_path / "images" / "demo.png"
segmentation_model = YOLO(seg_path.resolve(), task="segment")
obstacle_model = YOLO(obstacle_path.resolve(), task="detect")

video_path = Path("../../assets/videos/mini-video.mp4")
cap = cv2.VideoCapture(str(video_path))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # float `width`
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # float `height`
fps = int(cap.get(cv2.CAP_PROP_FPS))
# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter.fourcc(*"MP4V")
out = cv2.VideoWriter("test-video.mp4", fourcc, fps, (width, height))
i = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    # frame = cv2.flip(frame, 0)
    # frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        out_frame = process(frame, segmentation_model, obstacle_model)
    except Exception as exc:
        # cv2.imwrite(f"error{i}.png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"./errors/error{i}.png", frame)
        i += 1
        print(i)
        print("Error!")
        print("Error!")
        print("Error!")
        print("Error!")
        print("Error!")
        print("Error!")
        print("Error!")
        print(exc)
        continue

    # write the flipped frame
    out.write(out_frame)

    # cv2.imshow('frame', frame)

# Release everything if job is finished
cap.release()
out.release()
cv2.destroyAllWindows()
