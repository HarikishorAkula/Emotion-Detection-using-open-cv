import cv2
from deepface import DeepFace

faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Cannot open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale for Haar detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:
        # Draw rectangle around face
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)

        # Crop face region
        face_roi = frame[y:y+h, x:x+w]

        try:
            # Analyze emotions on the cropped face
            result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)

            # Handle DeepFace output format
            if isinstance(result, list):
                dominant_emotion = result[0]['dominant_emotion']
                emotions = result[0]['emotion']
            else:
                dominant_emotion = result['dominant_emotion']
                emotions = result['emotion']

            # Print full emotion dictionary in terminal
            print("Emotions:", emotions)
            print("Dominant emotion:", dominant_emotion)

            # Overlay dominant emotion above face
            cv2.putText(frame, dominant_emotion, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

        except Exception as e:
            print("DeepFace error:", e)

    # Show video window
    cv2.imshow('Emotion Detection', frame)

    # Press 'q' to quit
    if cv2.waitKey(2) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
