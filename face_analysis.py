import cv2
from deepface import DeepFace
import requests

# Increase timeout & retry for model downloads
requests.adapters.DEFAULT_RETRIES = 5
requests.adapters.DEFAULT_POOL_TIMEOUT = 300  # 300 seconds

# Load face cascade classifier
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Start capturing video
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame.")
        break

    # Convert to grayscale for detection
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rgb_frame = cv2.cvtColor(gray_frame, cv2.COLOR_GRAY2RGB)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        face_roi = rgb_frame[y:y + h, x:x + w]

        try:
            result = DeepFace.analyze(
                face_roi,
                actions=['emotion', 'age', 'gender', 'race'],
                enforce_detection=False
            )[0]

            # Extract attributes
            emotion = result['dominant_emotion']
            age = result['age']
            gender = result['dominant_gender']
            race = result['dominant_race']
            conf_emotion = result['emotion'][emotion]
            conf_gender = result['gender'][gender]
            conf_race = result['race'][race]

            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

            # Display results with confidence
            label = f"{emotion} ({conf_emotion:.2f}%) | {gender} ({conf_gender:.2f}%) | Age: {age} | {race} ({conf_race:.2f}%)"
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        except Exception as e:
            print("Analysis error:", e)

    # Show video output
    cv2.imshow('Real-time Face Analysis', frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
