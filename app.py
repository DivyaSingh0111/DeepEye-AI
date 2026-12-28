import base64
import binascii
import json
import os
from pathlib import Path
from collections import defaultdict, deque
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from prediction import Prediction

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)

# Size & Rate Limit Config (kept in sync with UI)
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(5 * 1024 * 1024)))  # 5 MB
# Base64 overhead is ~33%; allow slightly larger request envelope
app.config["MAX_CONTENT_LENGTH"] = int(MAX_IMAGE_BYTES * 1.4) + 10240

RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "10"))
RATE_LIMIT_WINDOW_SEC = int(os.getenv("RATE_LIMIT_WINDOW_SEC", "60"))

_request_log = defaultdict(deque)

def _is_rate_limited(client_ip: str) -> bool:
    now = time.monotonic()
    q = _request_log[client_ip]
    cutoff = now - RATE_LIMIT_WINDOW_SEC
    while q and q[0] < cutoff:
        q.popleft()
    if len(q) >= RATE_LIMIT_REQUESTS:
        return True
    q.append(now)
    return False

with (BASE_DIR / "predictions.json").open(encoding="utf-8") as f:
    PREDICTIONS = json.load(f)

EYE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)
PREDICTOR = Prediction()


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({
        "detected": False,
        "error": f"Image is too large. Maximum allowed size is {MAX_IMAGE_BYTES // (1024 * 1024)} MB."
    }), 413


@app.route("/")
def home():
    return render_template(
        "index.html",
        max_mb=MAX_IMAGE_BYTES // (1024 * 1024),
        rate_limit=RATE_LIMIT_REQUESTS,
        rate_window=RATE_LIMIT_WINDOW_SEC,
    )


@app.route("/upload")
def upload():
    return render_template(
        "predict.html",
        max_mb=MAX_IMAGE_BYTES // (1024 * 1024),
        rate_limit=RATE_LIMIT_REQUESTS,
        rate_window=RATE_LIMIT_WINDOW_SEC,
    )


@app.route("/predict", methods=["POST"])
def predict():
    forwarded_for = request.headers.get("X-Forwarded-For", "")
    client_ip = forwarded_for.split(",")[0].strip() if forwarded_for else (request.remote_addr or "unknown")
    if _is_rate_limited(client_ip):
        return jsonify({
            "detected": False,
            "error": f"Rate limit exceeded. Maximum {RATE_LIMIT_REQUESTS} requests per {RATE_LIMIT_WINDOW_SEC} seconds."
        }), 429

    payload = request.get_json(silent=True) or {}
    raw_b64 = payload.get("image")
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        return jsonify({"detected": False, "error": "Missing 'image' base64 payload."}), 400

    if "," in raw_b64:
        raw_b64 = raw_b64.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(raw_b64, validate=True)
    except binascii.Error:
        return jsonify({"detected": False, "error": "Invalid base64 image data."}), 400

    if len(img_bytes) > MAX_IMAGE_BYTES:
        return jsonify({
            "detected": False,
            "error": f"Image is too large. Maximum allowed size is {MAX_IMAGE_BYTES // (1024 * 1024)} MB."
        }), 413

    np_buf = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({"detected": False, "error": "Unable to decode image. Please upload a valid JPG or PNG."}), 400

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    eyes = EYE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(eyes) == 0:
        return jsonify({
            "detected": False,
            "message": "Eye is not recognized properly, retake and upload again!"
        })

    ex, ey, ew, eh = eyes[0]
    crop = img[ey:ey + eh, ex:ex + ew]
    class_idx, confidence = PREDICTOR.classify(crop)

    info = PREDICTIONS.get(str(class_idx), {
        "label": "Unknown",
        "severity": "warning",
        "message": "Unable to classify this image. Please consult a qualified eye specialist."
    })

    return jsonify({
        "detected": True,
        "class_id": str(class_idx),
        "confidence": round(confidence, 4),
        "label": info["label"],
        "severity": info["severity"],
        "message": info["message"],
    })


if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    port = int(os.getenv("PORT", "8080"))
    app.run(host="0.0.0.0", port=port, debug=debug)
