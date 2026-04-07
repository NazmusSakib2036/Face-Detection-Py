import os
os.environ["PYTHONUTF8"] = "1"

import cv2
from deepface import DeepFace

# Open webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    try:
        # Analyze face
        result = DeepFace.analyze(
            frame,
            actions=['age', 'gender'],
            enforce_detection=False
        )

        # If multiple faces detected
        if isinstance(result, list):
            result = result[0]
            
        age = result['age']
        gender = result['dominant_gender']

        # Show text on frame
        text = f"Age: {age} | Gender: {gender}"

        cv2.putText(
            frame,
            text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    except Exception as e:
        print("Error:", e)

    cv2.imshow("Age and Gender Detection", frame)

    # Press q to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()