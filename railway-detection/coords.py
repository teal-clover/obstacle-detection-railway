# %%
import matplotlib.pyplot as plt
import numpy as np
import cv2

from datetime import datetime
from ultralytics import YOLO

now = datetime.now()
now_text = f"{now.date()}-{now.hour}-{now.minute}-{now.second}"

MODEL_PATH = "../models/best.pt"
trained_model = YOLO(MODEL_PATH)

IMAGES = [
    "../images/railway0.jpg",
    "../images/railway1.jpg",
    "../images/railway2.jpeg",
    "../images/railway3.webp",
    "../images/railway4.jpeg",
    "../images/railway5.jpg",
    "../images/railway6.jpg",
    "../images/railway6-cropped.jpg",
    "../images/cows-railway.webp",
]

image = IMAGES[3]

results = trained_model(image)  # predict on an image
plt.imshow(results[0].plot())
plt.savefig(f"./results/{now_text}-prediction")

# %%
mask = results[0].masks
mask
img = cv2.imread(image)
print(img.shape)
# Create binary mask
len(results[0].masks.xy)

# %%
img = cv2.imread(image)

b_mask = np.zeros(img.shape, np.uint8)

#  Extract contour result
contour = results[0].masks.xy[0]
#  Changing the type
# contour = contour.astype(np.int32)
#  Reshaping
# contour = contour.reshape(-1, 1, 2)
from scipy.signal import savgol_filter

# Draw contour onto mask
# _ = cv2.drawContours(b_mask, [contour], -1, (255, 255, 255), cv2.FILLED)
# x_smooth = savgol_filter(contour[:, 0], window_length=11, polyorder=3)
# y_smooth = savgol_filter(contour[:, 1], window_length=11, polyorder=3)
# contour1 = np.column_stack([x_smooth, y_smooth])
# # contours = cv2.findContours(thresh,cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)[-2]
# # for contour in contours:
# ctr1 = np.array(contour1).reshape((-1,1,2)).astype(np.int32)
ctr = np.array(contour).reshape((-1,1,2)).astype(np.int32)
# print(contour.shape, ctr.shape)
# print(contour)
# print(ctr)
# cv2.drawContours(img, [ctr], 0, (0, 255, 0), 3)
cv2.fillPoly(b_mask, [ctr], (255, 255, 255))
plt.imshow(b_mask)
plt.savefig(f"./results/{now_text}-contour")
np.shape(contour)
# plt.imshow(im)
# plt.plot(results[0].masks.cpu().numpy())

# %%
b_mask = np.zeros(img.shape, np.uint8)


# reducing contour points
# Function to simplify contours
def simplify_contours(contours, epsilon=0.01):
    simplified_contours = []
    for contour in contours:
        # Approximate contour
        approx = cv2.approxPolyDP(contour, epsilon * cv2.arcLength(contour, True), True)
        simplified_contours.append(approx)
    return simplified_contours

simplified_contour = simplify_contours([contour])[0]
simplified_contour0 = cv2.convexHull(simplified_contour)
simplified_contour1 = simplify_contours([contour], epsilon=1)[0]
simplified_contour2 = simplify_contours([contour], epsilon=10)[0]
ctr = np.array(simplified_contour).reshape((-1,1,2)).astype(np.int32)
# print(contour.shape, ctr.shape)
# print(contour)
# print(ctr)
# cv2.drawContours(img, [ctr], 0, (0, 255, 0), 3)
cv2.fillPoly(b_mask, [ctr], (255, 255, 255))
plt.imshow(b_mask)
plt.savefig(f"./results/{now_text}-contour-simplified")

print(contour.shape)
print(simplified_contour.shape)
# np.max(contour, axis=1)

# %% [markdown]
# Skeletonize

# %%
detected_object = [[100, 100], [500, 100], [500, 500], [100, 500]]
ctr = np.array(detected_object).reshape((-1,1,2)).astype(np.int32)
cv2.fillPoly(b_mask, [ctr], (255, 255, 255))
plt.imshow(b_mask)


# %%
do2 = [[1500, 400], [2000, 400], [2000, 600], [1500, 600]]
ctr = np.array(do2).reshape((-1,1,2)).astype(np.int32)
cv2.fillPoly(b_mask, [ctr], (0, 255, 255))
plt.imshow(b_mask)


# %%
import shapely as sh

sc = np.array(simplified_contour).reshape((-1,2)).astype(np.int32)
print(sc)
# print(list(simplified_contour)[0])

rails = sh.Polygon(sc)
dt_obj = sh.Polygon(detected_object)
dt_obj2 = sh.Polygon(do2)
dt_obj.intersects(rails)

# %% [markdown]
# Stuff that helped me:
# - https://github.com/ultralytics/ultralytics/issues/13802
# - https://pyimagesearch.com/2021/10/06/opencv-contour-approximation/
# - https://answers.opencv.org/question/175974/approxpolydp-force-number-of-vertice-and-get-heuristic/
# 

# %% [markdown]
# Draw over images the shape


