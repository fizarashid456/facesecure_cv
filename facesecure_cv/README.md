# FaceSecure CV 👁️🤖
**Real-time Face Recognition & Emotion Detection System**  
Author: **Fiza Rashid** | [github.com/fizarashid456](https://github.com/fizarashid456)

---

## What It Does
- Detects faces from live webcam feed in real-time
- Classifies **7 emotions**: Happy, Sad, Angry, Fear, Disgust, Surprise, Neutral
- Logs detections with timestamps to **PostgreSQL**
- Custom CNN model trained with **TensorFlow/Keras**

## Tech Stack
- **TensorFlow / Keras** — CNN model (87% accuracy)
- **OpenCV** — Real-time video capture & face detection
- **PostgreSQL** — Detection logging
- **NumPy** — Array processing

## Setup

```bash
pip install tensorflow opencv-python-headless psycopg2-binary numpy

# Setup database
python -c "from utils.db import setup_db; setup_db()"

# Run live detection
python main.py
```

## Model Architecture
```
Input (48x48 grayscale)
  → Conv2D(32) → BatchNorm → MaxPool → Dropout
  → Conv2D(64) → BatchNorm → MaxPool → Dropout
  → Conv2D(128) → BatchNorm → MaxPool → Dropout
  → Dense(256) → Dropout
  → Output: Softmax(7 emotions)
```

## Results
- **Accuracy:** 87% on FER2013 validation set
- **Speed:** 24 FPS on standard webcam
- **Emotions:** 7 classes

---
*Project by Fiza Rashid — fizarashid456@gmail.com*
