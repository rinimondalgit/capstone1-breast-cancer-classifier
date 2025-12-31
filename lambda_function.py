import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import tensorflow as tf


MODELS_DIR = Path("models")
TFLITE_PATH = MODELS_DIR / "breast_cancer_classifier.tflite"
LABELS_PATH = MODELS_DIR / "labels.json"

# lazy-loaded globals
_LABELS = None
_INTERPRETER = None
_INPUT_DETAILS = None
_OUTPUT_DETAILS = None


def _load_labels():
    data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return data["labels"]


def _init_if_needed():
    global _LABELS, _INTERPRETER, _INPUT_DETAILS, _OUTPUT_DETAILS

    if _LABELS is None:
        _LABELS = _load_labels()

    if _INTERPRETER is None:
        interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
        interpreter.allocate_tensors()
        _INTERPRETER = interpreter
        _INPUT_DETAILS = interpreter.get_input_details()
        _OUTPUT_DETAILS = interpreter.get_output_details()


def preprocess_image(img: Image.Image, img_size: int = 224) -> np.ndarray:
    img = img.convert("RGB").resize((img_size, img_size))
    arr = np.asarray(img).astype("float32")

    # ResNet preprocess_input equivalent:
    arr = arr[..., ::-1]  # RGB -> BGR
    mean = np.array([103.939, 116.779, 123.68], dtype="float32")
    arr = arr - mean

    arr = np.expand_dims(arr, axis=0)
    return arr


def predict_proba(x: np.ndarray) -> np.ndarray:
    _INTERPRETER.set_tensor(_INPUT_DETAILS[0]["index"], x)
    _INTERPRETER.invoke()
    y = _INTERPRETER.get_tensor(_OUTPUT_DETAILS[0]["index"])[0]
    return y


def lambda_handler(event, context):
    """
    Expected event JSON:
    {"image": "<base64 string>"}
    """
    try:
        _init_if_needed()

        body = event.get("body", event)
        if isinstance(body, str):
            body = json.loads(body)

        b64 = body["image"]
        img_bytes = base64.b64decode(b64)
        img = Image.open(io.BytesIO(img_bytes))

        x = preprocess_image(img, img_size=224)
        proba = predict_proba(x)

        pred_idx = int(np.argmax(proba))
        result = {
            "predicted_class": _LABELS[pred_idx],
            "probabilities": {_LABELS[i]: float(proba[i]) for i in range(len(_LABELS))}
        }

        return {
            "statusCode": 200,
            "headers": {"content-type": "application/json"},
            "body": json.dumps(result),
        }

    except Exception as e:
        return {
            "statusCode": 500,
            "headers": {"content-type": "application/json"},
            "body": json.dumps({"error": str(e)}),
        }
