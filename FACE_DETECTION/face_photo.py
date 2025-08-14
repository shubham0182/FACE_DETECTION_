import cv2
import os
import time

# Create a folder to save captured images
save_folder = "captured_faces"
os.makedirs(save_folder, exist_ok=True)

# Load the pre-trained face detection model (Haar cascade)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Press 'q' to quit.")

face_detected_before = False  # Track face detection state

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

    if len(faces) > 0 and not face_detected_before:
        # Take a snapshot only once when face appears
        timestamp = int(time.time())
        file_path = os.path.join(save_folder, f"face_{timestamp}.jpg")
        cv2.imwrite(file_path, frame)
        print(f"Face detected! Saved at {file_path}")
        face_detected_before = True  # Mark that we've taken the picture

    elif len(faces) == 0:
        # Reset so that next time a face appears, we take another picture
        face_detected_before = False

    # Draw rectangles for visualization
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Face Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
