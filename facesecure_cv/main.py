"""
FaceSecure CV — Real-time Face Recognition & Emotion Detection
Author: Fiza Rashid | github.com/fizarashid456
"""

import cv2
import numpy as np
import psycopg2
from datetime import datetime
from facesecure_cv.model.emotion_model import EmotionClassifier
from facesecure_cv.utils.db import log_detection
from facesecure_cv.utils.face_detector import detect_faces

EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
EMOTION_COLORS = {
    'Happy':    (0, 255, 150),
    'Neutral':  (200, 200, 200),
    'Sad':      (255, 100, 50),
    'Angry':    (0, 50, 255),
    'Fear':     (255, 200, 0),
    'Surprise': (0, 200, 255),
    'Disgust':  (100, 255, 0),
}

def run_live_detection():
    """Main loop: capture webcam, detect faces, classify emotions, log to DB."""
    classifier = EmotionClassifier(model_path='model/emotion_cnn.h5')
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("[FaceSecure CV] Starting live detection... Press 'q' to quit.")
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        # Process every 2nd frame for performance
        if frame_count % 2 != 0:
            cv2.imshow("FaceSecure CV — Fiza Rashid", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            face_roi_resized = cv2.resize(face_roi, (48, 48))
            face_input = face_roi_resized.reshape(1, 48, 48, 1) / 255.0

            predictions = classifier.predict(face_input)
            emotion_idx = np.argmax(predictions)
            emotion = EMOTIONS[emotion_idx]
            confidence = float(predictions[0][emotion_idx])
            color = EMOTION_COLORS.get(emotion, (255, 255, 255))

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

            # Draw emotion label with background
            label = f"{emotion} ({confidence*100:.1f}%)"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x, y-30), (x+label_size[0]+8, y), color, -1)
            cv2.putText(frame, label, (x+4, y-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

            # Log to database (every 30 frames to avoid spam)
            if frame_count % 30 == 0 and confidence > 0.6:
                log_detection(emotion=emotion, confidence=confidence,
                              face_count=len(faces), timestamp=datetime.now())

        # Overlay info
        cv2.putText(frame, f"Faces: {len(faces)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 212), 2)
        cv2.putText(frame, "FaceSecure CV | Fiza Rashid", (20, H-20 if (H:=720) else 700),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

        cv2.imshow("FaceSecure CV — Fiza Rashid", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[FaceSecure CV] Detection stopped.")

if __name__ == "__main__":
    run_live_detection()
