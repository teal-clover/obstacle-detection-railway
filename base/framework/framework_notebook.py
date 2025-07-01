# %% [markdown]
# # YOLO Object Detection on a Single Image
# This notebook loads an image, runs YOLOv11 model prediction, draws bounding boxes, and displays the result.

# %%
from pathlib import Path

import cv2
from matplotlib import pyplot as plt
from ultralytics import YOLO

from base.framework.src.framework import draw_polygons_for_boxes

# %%
yolo = YOLO("yolo11n.pt")
image_path = Path("./assets/frame.jpg")
frame = cv2.imread(image_path)
# frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

results = yolo.predict(frame)

# print(results)
breakpoint()
frame_with_boxes = draw_polygons_for_boxes(frame.copy(), results[0])

plt.figure(figsize=(12, 8))
plt.imshow(frame_with_boxes)
plt.axis("off")
plt.title("YOLO Predictions")
plt.show()

# %%
