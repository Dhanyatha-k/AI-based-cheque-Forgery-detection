# inference.py
import os
from pathlib import Path
import joblib
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Paths (adjust if your project uses different names)
ENCODER_PATH = "models/encoder.h5"
PIPELINE_PATH = "models/classifier_pipeline.pkl"

# Expected input size (encoder expects (None, 128, 64, 1))
IMG_HEIGHT = 128
IMG_WIDTH  = 64

# cached objects
_encoder = None
_pipeline = None

def _load_encoder():
    global _encoder
    if _encoder is None:
        if not os.path.exists(ENCODER_PATH):
            raise FileNotFoundError(f"Encoder not found at: {ENCODER_PATH}")
        _encoder = load_model(ENCODER_PATH, compile=False)
        print(f"[inference] loaded encoder: {ENCODER_PATH}")
    return _encoder

def _load_pipeline():
    global _pipeline
    if _pipeline is None:
        if not os.path.exists(PIPELINE_PATH):
            raise FileNotFoundError(f"Classifier pipeline not found at: {PIPELINE_PATH}")
        _pipeline = joblib.load(PIPELINE_PATH)
        print(f"[inference] loaded pipeline: {PIPELINE_PATH}")
    return _pipeline

# Preprocess helpers ---------------------------------------------------------
def _preprocess_path(path):
    """Read grayscale image, resize correctly and return shape (1, H, W, 1)."""
    p = str(path)
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Could not read image: {p}")
    # cv2.resize: (width, height)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype("float32") / 255.0
    x = np.expand_dims(img, axis=-1)   # (H,W,1)
    x = np.expand_dims(x, axis=0)      # (1,H,W,1)

    # debug print (you can remove later)
    try:
        print(f"DEBUG_PREPROCESS: file={__file__} src={p} -> {x.shape}")
    except Exception:
        pass

    return x

def _preprocess_array(arr):
    """Accept a numpy array (H,W) or (H,W,1) or (1,H,W,1) and return (1,H,W,1)."""
    img = np.array(arr)
    if img.ndim == 4 and img.shape[0] == 1:
        # (1,H,W,1) already
        return img
    if img.ndim == 3 and img.shape[-1] == 3:
        # BGR/RGB -> grayscale
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.ndim == 3 and img.shape[-1] == 1:
        img = img[..., 0]
    # now img should be 2D
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype("float32") / 255.0
    x = np.expand_dims(img, axis=-1)
    x = np.expand_dims(x, axis=0)
    return x

# Embedding extraction ------------------------------------------------------
def get_embedding_from_path(path):
    enc = _load_encoder()
    x = _preprocess_path(path)
    emb = enc.predict(x)
    emb = np.asarray(emb).reshape((emb.shape[0], -1))
    # return the first sample embedding and its norm
    emb0 = emb[0]
    norm = float(np.linalg.norm(emb0))
    embn = emb0 / (norm or 1.0)
    return embn, norm

def get_embedding_from_array(arr):
    enc = _load_encoder()
    x = _preprocess_array(arr)
    emb = enc.predict(x)
    emb = np.asarray(emb).reshape((emb.shape[0], -1))
    emb0 = emb[0]
    norm = float(np.linalg.norm(emb0))
    embn = emb0 / (norm or 1.0)
    return embn, norm

# Optional reconstruction error function (if your project has one)
def _compute_recon_error_if_available(path_or_array):
    """
    Try to import compute_recon_error from inference or other module.
    Returns None if not available.
    """
    try:
        # If you have a function in another module, import it here.
        # from inference import compute_recon_error  # avoid circular import
        # If compute_recon_error lives in another file, import that module instead.
        from fix_and_compute_threshold import compute_recon_error
        if isinstance(path_or_array, (str, bytes)):
            return float(compute_recon_error(path_or_array))
        else:
            # if compute_recon_error expects array, adapt accordingly
            return float(compute_recon_error(path_or_array))
    except Exception:
        return None

# Main prediction -----------------------------------------------------------
def get_prediction(input_image) -> dict:
    """
    input_image: path (str) or numpy array
    Returns: dict with keys:
      - prediction: "genuine" / "forged"
      - prediction_raw: 0/1
      - score: probability for genuine (float in [0,1]) if available else None
      - reconstruction_error: float or None
      - fused_score: float or None
    """
    pipe = None
    try:
        pipe = _load_pipeline()
    except Exception as e:
        # pipeline missing -> still try to get embedding
        print(f"[inference] warning: could not load pipeline: {e}")

    # compute embedding + norm
    if isinstance(input_image, (str, bytes)):
        emb_vec, emb_norm = get_embedding_from_path(input_image)
    else:
        emb_vec, emb_norm = get_embedding_from_array(input_image)

    probs = None
    classes = None
    score_genuine = None
    prediction_raw = None

    if pipe is not None:
        try:
            # pipeline might expect a 2D vector: reshape accordingly
            X = emb_vec.reshape(1, -1)
            if hasattr(pipe, "predict_proba"):
                probs = pipe.predict_proba(X)[0]   # array of probs
            # classes_ if exists
            classes = getattr(pipe, "classes_", None)
            # compute a "genuine" probability assuming label 0 == genuine
            if probs is not None and classes is not None:
                classes_list = list(classes)
                if 0 in classes_list:
                    idx = classes_list.index(0)
                    score_genuine = float(probs[idx])
                else:
                    # fallback: assume first class is genuine
                    score_genuine = float(probs[0])
            elif probs is not None:
                score_genuine = float(probs[0])
            # raw prediction (0/1) according to pipeline
            try:
                prediction_raw = int(pipe.predict(X)[0])
            except Exception:
                prediction_raw = None
        except Exception as e:
            print("[inference] error running pipeline:", e)

    # reconstruction error if available
    rec_err = _compute_recon_error_if_available(input_image)

    # simple fusion: use classifier prob if present, else use rec_err heuristic
    fused_score = None
    if score_genuine is not None:
        fused_score = score_genuine
    elif rec_err is not None:
        # smaller reconstruction error -> more likely genuine -> invert
        # normalize rec_err roughly (you may replace with your real thresholding)
        fused_score = max(0.0, 1.0 - float(rec_err))
    else:
        fused_score = None

    # final label decision
    label = "forged"
    if score_genuine is not None:
        label = "genuine" if score_genuine >= 0.5 else "forged"
    elif fused_score is not None:
        label = "genuine" if fused_score >= 0.5 else "forged"
    else:
        label = "forged"

    result = {
        "prediction": label,
        "prediction_raw": prediction_raw if prediction_raw is not None else (0 if label=="genuine" else 1),
        "score": score_genuine,
        "reconstruction_error": rec_err,
        "fused_score": fused_score,
        "embedding_norm": float(emb_norm)
    }
    return result
