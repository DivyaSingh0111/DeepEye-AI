from pathlib import Path
import cv2
import numpy as np
from keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "Model" / "mobilenet.h5"


class Prediction:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self.model = load_model(self.model_path, compile=False)

    def classify(self, img_bgr: np.ndarray) -> tuple[int, float]:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        x = img_resized.astype(np.float32) / 255.0
        x = np.expand_dims(x, axis=0)

        preds = self.model.predict(x, verbose=0)[0]
        class_idx = int(np.argmax(preds))
        confidence = float(preds[class_idx])
        return class_idx, confidence