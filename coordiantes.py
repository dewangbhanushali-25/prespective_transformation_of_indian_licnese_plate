import cv2
import numpy as np

def order_points(pts):
    rect = np.zeros((4,2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def find_corners(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3,3), 0)
    th = cv2.adaptiveThreshold(blur, 255,
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 21, 9)

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, th

    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.03 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4,2).astype("float32")
            return order_points(pts), th

    # fallback – use minAreaRect
    rect = cv2.minAreaRect(cnts[0])
    box = cv2.boxPoints(rect).astype("float32")
    return order_points(box), th


# -------------------------
# MAIN: try on ONE image
# -------------------------
img = cv2.imread("test_image.jpg")   # <--- change filename if needed

corners, debug = find_corners(img)

if corners is None:
    print("Could not detect corners")
    exit()

print("\nDetected 4 corner coordinates (TL, TR, BR, BL):")
for i, (x,y) in enumerate(corners):
    print(f"{i}: ({x}, {y})")

# draw corners for visualization
vis = img.copy()
for (x,y) in corners:
    cv2.circle(vis, (int(x), int(y)), 6, (0,255,0), -1)
cv2.polylines(vis, [corners.astype(int)], True, (0,255,0), 2)

cv2.imwrite("corners_detected.jpg", vis)
print("\nSaved: corners_detected.jpg")

# OPTIONAL: perspective warp
dst_w, dst_h = 420, 90
dst = np.array([[0,0],[dst_w-1,0],[dst_w-1,dst_h-1],[0,dst_h-1]], dtype=np.float32)
H = cv2.getPerspectiveTransform(corners, dst)
warped = cv2.warpPerspective(img, H, (dst_w, dst_h))
cv2.imwrite("one_rectified.png", warped)
print("Saved: one_rectified.png")
