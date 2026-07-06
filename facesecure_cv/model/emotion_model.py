"""
Emotion CNN Model — TensorFlow/Keras
Author: Fiza Rashid
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class EmotionClassifier:
    def __init__(self, model_path: str = None):
        if model_path:
            try:
                self.model = keras.models.load_model(model_path)
                print(f"[EmotionClassifier] Loaded model from {model_path}")
            except:
                print("[EmotionClassifier] Model file not found, building new model.")
                self.model = self._build_model()
        else:
            self.model = self._build_model()

    def _build_model(self):
        """Build CNN architecture for emotion classification."""
        model = keras.Sequential([
            # Block 1
            layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(48,48,1)),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3,3), activation='relu', padding='same'),
            layers.MaxPooling2D(2,2),
            layers.Dropout(0.25),

            # Block 2
            layers.Conv2D(64, (3,3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3,3), activation='relu', padding='same'),
            layers.MaxPooling2D(2,2),
            layers.Dropout(0.25),

            # Block 3
            layers.Conv2D(128, (3,3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3,3), activation='relu', padding='same'),
            layers.MaxPooling2D(2,2),
            layers.Dropout(0.4),

            # Dense layers
            layers.Flatten(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(7, activation='softmax')  # 7 emotions
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

    def predict(self, face_input: np.ndarray) -> np.ndarray:
        """Predict emotion from preprocessed face image."""
        return self.model.predict(face_input, verbose=0)

    def train(self, train_gen, val_gen, epochs=50):
        """Train the model on FER2013 or custom dataset."""
        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5),
            keras.callbacks.ModelCheckpoint('model/emotion_cnn.h5', save_best_only=True)
        ]
        history = self.model.fit(
            train_gen, validation_data=val_gen,
            epochs=epochs, callbacks=callbacks
        )
        return history

    def save(self, path='model/emotion_cnn.h5'):
        self.model.save(path)
        print(f"[EmotionClassifier] Model saved to {path}")
