from ultralytics import YOLO
import cv2

# Load pretrained YOLOv8 model (use small model for speed)
model = YOLO("yolov8n.pt")  

# Read image
image = cv2.imread("people.jpg")  # Replace with your image

# Run detection
results = model(image)

# Show bounding boxes and detected objects
results[0].show()

# Optional: Save output
results[0].save("people_output.jpg")


