import cv2
import numpy as np

# Load pre-trained DNN face detector
prototxt_path = "deploy.prototxt"
model_path = "res10_300x300_ssd_iter_140000.caffemodel"

net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)

# Load image
image = cv2.imread("pic2.jpg")
if image is None:
    print("❌ Error: Could not read image.")
    exit()

(h, w) = image.shape[:2]

# Prepare blob for DNN
blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0,
                             (300, 300), (104.0, 177.0, 123.0))
net.setInput(blob)
detections = net.forward()

# Draw detections
count = 0
for i in range(0, detections.shape[2]):
    confidence = detections[0, 0, i, 2]
    if confidence > 0.5:
        count += 1
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")
        cv2.rectangle(image, (startX, startY), (endX, endY), (0, 255, 0), 2)

cv2.putText(image, f"Faces detected: {count}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

# Show output
cv2.imshow("DNN Face Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()