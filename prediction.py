import os
from pathlib import Path
import cv2
import numpy as np
from keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = Path(os.getenv("DEEPEYE_MODEL_PATH", BASE_DIR / "Model" / "mobilenet.h5"))
DEFAULT_SAVEDMODEL_DIR = Path(os.getenv("DEEPEYE_SAVEDMODEL_DIR", BASE_DIR / "Model" / "mobilenet_savedmodel"))


class Prediction:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self.is_fallback = False
        self.model = None
        self._savedmodel_fn = None

        explicit_savedmodel = os.getenv("DEEPEYE_SAVEDMODEL_DIR")
        if explicit_savedmodel and Path(explicit_savedmodel).exists():
            savedmodel_path = Path(explicit_savedmodel)
            import tensorflow as tf
            imported = tf.saved_model.load(str(savedmodel_path))
            infer = imported.signatures.get("serving_default") or next(iter(imported.signatures.values()))
            out_key = next(iter(infer.structured_outputs.keys()))
            self._savedmodel_fn = (infer, out_key)
        elif self.model_path.exists():
            self.model = load_model(self.model_path, compile=False)
        elif DEFAULT_SAVEDMODEL_DIR.exists():
            import tensorflow as tf
            imported = tf.saved_model.load(str(DEFAULT_SAVEDMODEL_DIR))
            infer = imported.signatures.get("serving_default") or next(iter(imported.signatures.values()))
            out_key = next(iter(infer.structured_outputs.keys()))
            self._savedmodel_fn = (infer, out_key)
        elif os.getenv("ALLOW_DUMMY_MODEL") == "1":
            from keras.applications import MobileNetV2
            n = int(os.getenv("DEEPEYE_NUM_CLASSES", "5"))
            self.model = MobileNetV2(weights=None, input_shape=(224, 224, 3), classes=n)
            self.is_fallback = True
        else:
            raise FileNotFoundError(
                f"Missing weights at {self.model_path} and SavedModel at {DEFAULT_SAVEDMODEL_DIR}"
            )

    def _preprocess(self, img_bgr: np.ndarray) -> np.ndarray:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        return np.expand_dims(img_resized.astype(np.float32) / 255.0, axis=0)

    def _predict_raw(self, x: np.ndarray) -> np.ndarray:
        if self._savedmodel_fn is not None:
            import tensorflow as tf
            infer, out_key = self._savedmodel_fn
            res = infer(tf.convert_to_tensor(x, dtype=tf.float32))
            val = res[out_key] if out_key in res else next(iter(res.values()))
            return np.asarray(val.numpy()[0], dtype=np.float64)
        return np.asarray(self.model.predict(x, verbose=0)[0], dtype=np.float64)

    def classify(self, img_bgr: np.ndarray) -> tuple[int, float]:
        x = self._preprocess(img_bgr)
        preds = self._predict_raw(x)
        idx = int(np.argmax(preds))
        return idx, float(preds[idx])

    def predict_proba(self, img_bgr):
        x = self._preprocess(img_bgr)
        raw = self._predict_raw(x)
        if raw.min() < 0.0 or not np.isclose(raw.sum(), 1.0, atol=1e-2):
            exp_p = np.exp(raw - np.max(raw))
            raw = exp_p / np.sum(exp_p)
        return raw
