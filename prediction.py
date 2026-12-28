import os
from pathlib import Path
import cv2
import numpy as np
from keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = Path(os.getenv("DEEPEYE_MODEL_PATH", BASE_DIR / "Model" / "mobilenet.h5"))

class Prediction:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self.is_fallback = False
        if self.model_path.exists():
            self.model = load_model(self.model_path, compile=False)
        elif os.getenv("ALLOW_DUMMY_MODEL") == "1":
            from keras.applications import MobileNetV2
            n = int(os.getenv("DEEPEYE_NUM_CLASSES", "5"))
            self.model = MobileNetV2(weights=None, input_shape=(224, 224, 3), classes=n)
            self.is_fallback = True
        else:
            raise FileNotFoundError(f"Missing weights at {self.model_path}")

    def classify(self, img_bgr: np.ndarray) -> tuple[int, float]:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        x = np.expand_dims(img_resized.astype(np.float32) / 255.0, axis=0)
        preds = self.model.predict(x, verbose=0)[0]
        idx = int(np.argmax(preds))
        return idx, float(preds[idx])

    def predict_proba(self, img_bgr):
        import cv2
        import numpy as np
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        x = np.expand_dims(img_resized.astype(np.float32) / 255.0, axis=0)
        raw = np.asarray(self.model.predict(x, verbose=0)[0], dtype=np.float64)
        if raw.min() < 0.0 or not np.isclose(raw.sum(), 1.0, atol=1e-2):
            exp_p = np.exp(raw - np.max(raw))
            raw = exp_p / np.sum(exp_p)
        return raw
