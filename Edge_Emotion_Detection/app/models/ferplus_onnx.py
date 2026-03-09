import os
import cv2
import numpy as np
import onnxruntime as ort

FERPLUS_LABELS = ["neutral","happiness","surprise","sadness","anger","disgust","fear","contempt"]

class EmotionFERPlusONNX:
    def __init__(self, model_path: str, provider: str = "auto"):
        self.model_path = model_path
        providers = None
        if provider == "cuda":
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        elif provider == "cpu":
            providers = ['CPUExecutionProvider']
        else:
            # auto: try CUDA then CPU
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        # Get input/output names once
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    @staticmethod
    def _preprocess(face_bgr: np.ndarray) -> np.ndarray:
        # Convert to grayscale 64x64, float32
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        # Optional: CLAHE can help on lighting; keep light to match training
        gray = cv2.equalizeHist(gray)
        img = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32)
        # Model expects [1,1,64,64]; scale 0..255 as-is is common for FER+
        img = np.expand_dims(np.expand_dims(img, axis=0), axis=0)
        return img

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(x)
        return e / np.sum(e, axis=-1, keepdims=True)

    def infer(self, face_bgr: np.ndarray) -> dict:
        inp = self._preprocess(face_bgr)
        outputs = self.session.run([self.output_name], {self.input_name: inp})[0]
        # outputs shape [1,8] logits
        probs = self._softmax(outputs)[0].astype(float).tolist()
        # Map to labels
        return {label: probs[i] for i, label in enumerate(FERPLUS_LABELS)}
