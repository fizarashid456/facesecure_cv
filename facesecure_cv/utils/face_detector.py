"""
Face Detector — Haar cascade face detection wrapper
Author: Fiza Rashid | github.com/fizarashid456
"""

import cv2

_face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


def detect_faces(gray_frame, scale_factor: float = 1.1, min_neighbors: int = 5, min_size=(48, 48)):
    """
    Detect faces in a grayscale frame.

    Args:
        gray_frame: single-channel (grayscale) image as a numpy array.
        scale_factor: how much the image size is reduced at each image scale.
        min_neighbors: how many neighbors each candidate rectangle should retain.
        min_size: minimum possible face size; smaller objects are ignored.

    Returns:
        A list of (x, y, w, h) bounding boxes, one per detected face.
    """
    faces = _face_cascade.detectMultiScale(
        gray_frame,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size
    )
    return faces
