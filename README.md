# EXP-12 – PROJECT: Face Detection with Haar Cascades

### NAME: LORENA AVELYN R

### REG NO: 212224040174

## Aim

To write a Python program using OpenCV to perform the following image manipulations: extract the ROI (Region of Interest) from an image, perform handwriting detection using edge detection and contours, perform object detection with labels using MobileNet-SSD, perform face detection and eye detection in static images using Haar Cascades, and perform face detection with label in real-time video from the webcam (using Matplotlib for display).

## Software Required

- Anaconda - Python 3.7
- OpenCV
- NumPy
- Matplotlib

## Algorithm

### I) Image Segmentation using Region of Interest

Step 1: Import the required libraries.

Step 2: Read the input image and convert it from BGR to RGB.

Step 3: Display the original image.

Step 4: Define the Region of Interest using the specified coordinates.

Step 5: Create a blank mask of the same size as the original image and place the ROI on the mask.

Step 6: Perform bitwise conjunction using `cv2.bitwise_and()`.

Step 7: Convert the segmented ROI to RGB and display the result.

### II) Handwriting Detection in an Image

Step 1: Import the required libraries and read the input image.

Step 2: Convert the image to grayscale.

Step 3: Apply Gaussian blur using a 5 x 5 kernel to reduce noise.

Step 4: Apply the Canny edge detector with thresholds 50 and 150.

Step 5: Find contours in the edged image using `cv2.findContours()`.

Step 6: Filter contours based on area greater than 50 and draw bounding boxes around them.

Step 7: Display the handwriting detection result.

### III) Object Detection with Labels using MobileNet-SSD

Step 1: Import the required libraries.

Step 2: Set the MobileNet-SSD configuration file and weights file.

Step 3: Load the pretrained MobileNet-SSD model using `cv2.dnn.readNetFromCaffe()`.

Step 4: Create the class label dictionary.

Step 5: Read the input image, obtain its height and width and create a blob using `cv2.dnn.blobFromImage()`.

Step 6: Set the model input and perform forward propagation.

Step 7: Select detections with confidence greater than 0.5, obtain the class label and bounding box, and draw them on the image.

Step 8: Display the final object detection result.

### IV) Face Detection and Eye Detection using Haar Cascades

Step 1: Load the face and eye Haar cascade classifiers using `cv2.CascadeClassifier()`.

Step 2: Convert the image to grayscale and detect faces using `detectMultiScale()`.

Step 3: Draw a bounding box and the label 'Face' around every detected face.

Step 4: Detect eyes inside every detected face region and draw bounding boxes around them.

Step 5: Capture frames from the webcam with `cv2.VideoCapture(0)`, apply the face detection on every frame and display it using Matplotlib.

## Program


```python

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert the image into RGB
image = cv2.imread('Ip2.jpg')  # Replace with your image path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Step 4: Set the pixels to display the ROI (Region of Interest)
# Define the coordinates for the Region of Interest (ROI)
# (startY:endY, startX:endX)
roi = image[100:420, 200:550]  # ROI coordinates (adjust as needed)

# Create a blank mask of the same size as the original image
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi

# Step 5: Perform bitwise conjunction of the two arrays using bitwise_and
segmented_roi = cv2.bitwise_and(image, mask)

# Step 6: Display the segmented ROI from the image
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert it to RGB for displaying
image = cv2.imread('your_image_1.jpg')  # Replace with your actual image file path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB

# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Step 3: Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)  # Apply Gaussian blur (5x5 kernel)

# Step 5: Use Canny edge detector to find edges
edges = cv2.Canny(blurred_image, 50, 150)  # Detect edges using Canny (thresholds 50 and 150)

# Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

# Step 6: Find contours in the edged image
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Step 7: Filter contours based on area and draw bounding boxes
result_image = image.copy()  # Create a copy of the original image to draw bounding boxes
for contour in contours:
    if cv2.contourArea(contour) > 50:  # Filter out small areas
        x, y, w, h = cv2.boundingRect(contour)  # Get the bounding box for the contour
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw the rectangle

# Handwriting Detection Result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Read the image and convert it to RGB for displaying
image = cv2.imread('your_image_1.jpg')  # Replace with your actual image file path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert BGR to RGB

# Original Image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

# Step 2: Convert the image to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)  # Convert to grayscale

# Step 3: Apply Gaussian blur to reduce noise
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)  # Apply Gaussian blur (5x5 kernel)

# Step 5: Use Canny edge detector to find edges
edges = cv2.Canny(blurred_image, 50, 150)  # Detect edges using Canny (thresholds 50 and 150)

# Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

# Step 6: Find contours in the edged image
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Step 7: Filter contours based on area and draw bounding boxes
result_image = image.copy()  # Create a copy of the original image to draw bounding boxes
for contour in contours:
    if cv2.contourArea(contour) > 50:  # Filter out small areas
        x, y, w, h = cv2.boundingRect(contour)  # Get the bounding box for the contour
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)  # Draw the rectangle

# Handwriting Detection Result
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
plt.show()

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Set the config file and weights (MobileNet-SSD: https://github.com/chuanqi305/MobileNet-SSD)
config_file = 'deploy.prototxt'  # Path to the config file
weights = 'mobilenet_iter_73000.caffemodel'  # Path to the weights file

# Step 2: Use a pretrained DNN model (MobileNet-SSD)
net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Step 4: Create a class label dictionary
class_labels = {0: 'background', 1: 'aeroplane', 2: 'bicycle', 3: 'bird', 4: 'boat',
                5: 'bottle', 6: 'bus', 7: 'car', 8: 'cat', 9: 'chair', 10: 'cow', 11: 'diningtable',
                12: 'dog', 13: 'horse', 14: 'motorbike', 15: 'person', 16: 'pottedplant', 17: 'sheep',
                18: 'sofa', 19: 'train', 20: 'tvmonitor'}

# Step 5: Read the image
image = cv2.imread('download.webp')  # Replace with your image path
(h, w) = image.shape[:2]

# Convert image to RGB for displaying with Matplotlib
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)

# Step 6: Set the model input and perform detection
net.setInput(blob)
detections = net.forward()

# Step 7: Flatten the index, confidence
for i in range(detections.shape[2]):
    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:  # Confidence threshold
        index = int(detections[0, 0, i, 1])  # Get class index
        label = class_labels[index]  # Get label name
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

        # Step 8: Draw rectangles and labels on the image
        cv2.rectangle(image_rgb, (startX, startY), (endX, endY), (0, 255, 0), 2)
        cv2.putText(image_rgb, label, (startX, startY - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

# Step 9: Display the image using Matplotlib
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the face and eye Haar cascade classifiers
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier('haarcascade_eye.xml')

def detect_face(img):
    # Detect faces and draw a labelled bounding box around each of them
    face_img = img.copy()
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
    for (x, y, w, h) in faces:
        cv2.rectangle(face_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(face_img, 'Face', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return face_img

def detect_eyes(img):
    # Detect eyes inside every detected face and draw a bounding box around them
    eye_img = img.copy()
    gray = cv2.cvtColor(eye_img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)
    for (x, y, w, h) in faces:
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = eye_img[y:y + h, x:x + w]
        eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=8)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)
    return eye_img

# Face detection with label
image = cv2.imread('Ip2.jpg')
result = detect_face(image)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Face Detection using Haar Cascade")
plt.axis('off')
plt.show()

# Eye detection
result = detect_eyes(image)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Eye Detection using Haar Cascade")
plt.axis('off')
plt.show()

# Face detection with label in real-time video from webcam (displayed using Matplotlib)
from IPython.display import clear_output

cap = cv2.VideoCapture(0)

for _ in range(100):  # read 100 frames; press the stop button in Jupyter to exit earlier
    ret, frame = cap.read()
    if not ret:
        break
    frame = detect_face(frame)
    plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    plt.title("Real-time Face Detection")
    plt.axis('off')
    plt.show() 
    clear_output(wait=True)

cap.release()

```

## Output

<img width="672" height="477" alt="Screenshot 2026-12-08 002142" src="https://github.com/user-attachments/assets/6b0e5f16-4569-46e8-9d86-f6b26f01540f" />


### Segmented ROI
<img width="672" height="477" alt="Screenshot 2026-12-08 002227" src="https://github.com/user-attachments/assets/c41841f1-d504-4665-90ca-a32060c036c1" />

### Original Handwriting Image


<img width="672" height="307" alt="Screenshot 2026-12-08 002310" src="https://github.com/user-attachments/assets/6dbd3680-215f-45ad-aa7d-b3c6ebfdcfb1" />



### Canny Edge Detection
<img width="672" height="297" alt="Screenshot 2026-12-08 002804" src="https://github.com/user-attachments/assets/ab15df00-3503-4177-8ae8-71defbd3f45f" />



### Handwriting Detection

<img width="672" height="302" alt="Screenshot 2026-12-08 002926" src="https://github.com/user-attachments/assets/6b2c1330-1de7-4aa2-9579-17d910a430ba" />



### Object Detection with MobileNet-SSD
<img width="672" height="492" alt="Screenshot 2026-12-08 003030" src="https://github.com/user-attachments/assets/574fd796-46ed-4fe4-ad3f-be3d9e2f5d0b" />



### Face Detection with Haar Cascade

<img width="672" height="472" alt="Screenshot 2026-12-08 003101" src="https://github.com/user-attachments/assets/bf160138-944e-4088-bce9-b0d67520c591" />

### Eye Detection with Haar Cascade
<img width="672" height="488" alt="Screenshot 2026-12-08 003140" src="https://github.com/user-attachments/assets/32247e67-654d-43a2-90d7-09fcdc4d8081" />



### Real-time Face Detection using Webcam

<img width="672" height="475" alt="Screenshot 2026-12-07 201755" src="https://github.com/user-attachments/assets/5e029ffe-479a-431d-8136-460d5d283a64" />

## Result

Thus, ROI segmentation, handwriting detection, object detection using MobileNet-SSD, and face and eye detection using Haar Cascades were implemented successfully using OpenCV and Python.
