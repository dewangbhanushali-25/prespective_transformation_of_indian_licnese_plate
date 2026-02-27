import cv2
import numpy as np

# your points
pts = np.array([
    [1.40,  -4.47],
    [216.24, 31.01],
    [204.72, 100.73],
    [-10.12, 65.26]
], dtype="float32")

img = cv2.imread("image3.jpg")   # your plate image here

# clip negatives so they stay inside image
pts[:,0] = np.clip(pts[:,0], 0, img.shape[1]-1)
pts[:,1] = np.clip(pts[:,1], 0, img.shape[0]-1)

# order them (TL, TR, BR, BL)
def order_points(pts):
    rect = np.zeros((4,2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]    # TL
    rect[2] = pts[np.argmax(s)]    # BR
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)] # TR
    rect[3] = pts[np.argmax(diff)] # BL
    return rect

src = order_points(pts)

# choose output size for plate rectification
dst_w, dst_h = 420, 90

dst = np.array([
    [0,0],
    [dst_w-1, 0],
    [dst_w-1, dst_h-1],
    [0, dst_h-1]
], dtype="float32")

# compute homography
H = cv2.getPerspectiveTransform(src, dst)

# warp to front-view plate
warped = cv2.warpPerspective(img, H, (dst_w, dst_h))

cv2.imwrite("rectified3.png", warped)
print("Rectified image saved as rectified.png")
