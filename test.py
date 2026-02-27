import cv2
import numpy as np

# ------------------------------------------
# Utility: order four points consistently
# ------------------------------------------
def order_points(pts):
    rect = np.zeros((4,2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]    # Top-left
    rect[2] = pts[np.argmax(s)]    # Bottom-right

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)] # Top-right
    rect[3] = pts[np.argmax(diff)] # Bottom-left
    return rect

# ------------------------------------------
# Detect 4 corners of the plate
# ------------------------------------------
def find_corners(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # Stronger threshold for small plates
    th = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 7
    )

    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not cnts:
        return None, th

    # Largest contour
    cnt = max(cnts, key=cv2.contourArea)

    # Try polygon approx
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

    if len(approx) == 4:
        corners = approx.reshape(4,2).astype("float32")
        return order_points(corners), th

    # Fallback to rotated rectangle
    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    box = np.array(box, dtype="float32")
    return order_points(box), th

# ------------------------------------------
# Main: Load ONE image and rectify it
# ------------------------------------------
image_path = "image3.jpg"   # <-- CHANGE your file name here
img = cv2.imread(image_path)

if img is None:
    print("Error: Image not found.")
    exit()

corners, debug = find_corners(img)

if corners is None:
    print("Could not detect plate shape.")
    exit()

print("\nDetected Corners (TL, TR, BR, BL):")
for i, (x, y) in enumerate(corners):
    print(f"{i}: ({x:.2f}, {y:.2f})")

# ------------------------------------------
# Draw corners for visualization
# ------------------------------------------
vis = img.copy()
for (x, y) in corners:
    cv2.circle(vis, (int(x), int(y)), 5, (0,255,0), -1)
cv2.polylines(vis, [corners.astype(int)], True, (0,255,0), 2)
cv2.imwrite("corners_detected3.jpg", vis)
print("Saved: corners_detected.jpg")

# ------------------------------------------
# Perspective Transform (Warp)
# ------------------------------------------
dst_w, dst_h = 420, 90  # Good size for Indian plates

dst = np.array([
    [0, 0],
    [dst_w - 1, 0],
    [dst_w - 1, dst_h - 1],
    [0, dst_h - 1] 
], dtype="float32")

H = cv2.getPerspectiveTransform(corners, dst)
warped = cv2.warpPerspective(img, H, (dst_w, dst_h))
cv2.imwrite("rectified3.png", warped)

print("Saved: rectified.png")
