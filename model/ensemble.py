"""
NeuroLock AI v2 — Ensemble Predictor + Test Time Augmentation
Combines Mini-Xception + MobileNetV2 for max accuracy
"""

import numpy as np
import cv2
import os
import tensorflow as tf
from model.architecture import EMOTION_LABELS, INPUT_SHAPE
from model.mobilenet_model import INPUT_SHAPE_MOBILENET


class EnsemblePredictor:
    """
    Combines two models with TTA for best accuracy.
    Falls back to single model if only one is available.
    """

    def __init__(self, xception_path: str = None, mobilenet_path: str = None,
                 use_tta: bool = True, tta_steps: int = 5):
        self.models = []
        self.model_names = []
        self.use_tta = use_tta
        self.tta_steps = tta_steps
        self.emotion_labels = EMOTION_LABELS

        if xception_path and os.path.exists(xception_path):
            m = tf.keras.models.load_model(xception_path)
            self.models.append(('xception', m, INPUT_SHAPE))
            print(f"  ✓ Loaded Mini-Xception: {xception_path}")

        if mobilenet_path and os.path.exists(mobilenet_path):
            m = tf.keras.models.load_model(mobilenet_path)
            self.models.append(('mobilenet', m, INPUT_SHAPE_MOBILENET))
            print(f"  ✓ Loaded MobileNetV2:   {mobilenet_path}")

        if not self.models:
            raise ValueError("No models found! Train first: python train.py --dataset archive")

        print(f"  Ensemble: {len(self.models)} model(s), TTA={'on' if use_tta else 'off'}")

        # Warm up
        dummy_bgr = np.zeros((64, 64, 3), dtype=np.uint8)
        self.predict(dummy_bgr)

    def _preprocess(self, face_bgr: np.ndarray, target_size: tuple) -> np.ndarray:
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        h, w = target_size[0], target_size[1]
        resized = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        norm = resized.astype(np.float32) / 255.0
        return norm.reshape(1, h, w, 1)

    def _tta_augment(self, face_bgr: np.ndarray, target_size: tuple) -> list:
        """Generate TTA variants: original + flipped + slight rotations."""
        variants = []
        h, w = target_size[0], target_size[1]

        # Original
        variants.append(self._preprocess(face_bgr, target_size))

        # Horizontal flip
        flipped = cv2.flip(face_bgr, 1)
        variants.append(self._preprocess(flipped, target_size))

        # Slight brightness variation
        bright = cv2.convertScaleAbs(face_bgr, alpha=1.1, beta=10)
        variants.append(self._preprocess(bright, target_size))

        dark = cv2.convertScaleAbs(face_bgr, alpha=0.9, beta=-10)
        variants.append(self._preprocess(dark, target_size))

        # Slight rotation
        M = cv2.getRotationMatrix2D((face_bgr.shape[1]//2, face_bgr.shape[0]//2), 5, 1)
        rotated = cv2.warpAffine(face_bgr, M, (face_bgr.shape[1], face_bgr.shape[0]))
        variants.append(self._preprocess(rotated, target_size))

        return variants[:self.tta_steps]

    def predict(self, face_bgr: np.ndarray) -> dict:
        """
        Run ensemble prediction on a face crop (BGR numpy array).
        Returns dict with emotions, dominant, confidence.
        """
        all_probs = []

        for name, model, shape in self.models:
            if self.use_tta:
                variants = self._tta_augment(face_bgr, shape)
                probs_list = [model.predict(v, verbose=0)[0] for v in variants]
                avg_probs = np.mean(probs_list, axis=0)
            else:
                tensor = self._preprocess(face_bgr, shape)
                avg_probs = model.predict(tensor, verbose=0)[0]

            all_probs.append(avg_probs)

        # Average across models (equal weight)
        final_probs = np.mean(all_probs, axis=0)

        emotions = {label: float(round(prob, 4))
                    for label, prob in zip(self.emotion_labels, final_probs)}
        dominant = max(emotions, key=emotions.get)

        return {
            'emotions':    emotions,
            'dominant':    dominant,
            'confidence':  round(float(emotions[dominant]), 4),
            'model_count': len(self.models),
        }
