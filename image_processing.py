import cv2
import numpy as np

# === Load image ===
image_path = "images.jpg"
image = cv2.imread(image_path)

if image is None:
    print("❌ Error: Image not found!")
    exit()

print("✅ Image loaded successfully.")
image = cv2.resize(image, (400, 400))

# === Image Processing Techniques ===
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(image, (7, 7), 0)
edges = cv2.Canny(image, 100, 200)
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
kernel = np.ones((5, 5), np.uint8)
eroded = cv2.erode(thresh, kernel, iterations=1)
dilated = cv2.dilate(thresh, kernel, iterations=1)
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
equalized = cv2.equalizeHist(gray)
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contour_img = image.copy()
cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)

# === Helper to stack images ===
def stack_images(img_list, scale=0.4):
    resized = []
    for img in img_list:
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img = cv2.resize(img, (int(img.shape[1]*scale), int(img.shape[0]*scale)))
        resized.append(img)
    return np.hstack(resized)

# === Create each row ===
row1 = stack_images([image, gray, blur, edges])
row2 = stack_images([thresh, eroded, dilated, equalized])
row3 = stack_images([hsv, lab, contour_img])

# === Make all rows same width ===
min_width = min(row1.shape[1], row2.shape[1], row3.shape[1])
row1 = cv2.resize(row1, (min_width, row1.shape[0]))
row2 = cv2.resize(row2, (min_width, row2.shape[0]))
row3 = cv2.resize(row3, (min_width, row3.shape[0]))

# === Combine vertically ===
combined = np.vstack([row1, row2, row3])

cv2.imshow("Image Processing Techniques", combined)
cv2.waitKey(0)
cv2.destroyAllWindows()