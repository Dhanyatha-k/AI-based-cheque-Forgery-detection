# main.py
import os
import traceback
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
import numpy as np
import joblib
import tensorflow as tf

# --- Config / paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
ENCODER_PATH = os.path.join(MODELS_DIR, "encoder.h5")
AUTOENCODER_PATH = os.path.join(MODELS_DIR, "autoencoder.h5")     # optional
PIPELINE_PATH = os.path.join(MODELS_DIR, "classifier_pipeline.pkl")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "temp_uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTS = {"png", "jpg", "jpeg", "bmp"}

# --- Flask app ---
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB max file size (adjust if needed)


# --- helper: allowed file extension ---
def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTS


# --- Load models at import time (so they load once) ---
encoder = None
autoencoder = None
pipeline = None

# Load encoder
if os.path.exists(ENCODER_PATH):
    try:
        encoder = tf.keras.models.load_model(ENCODER_PATH)
        encoder.trainable = False
        print("Loaded encoder from", ENCODER_PATH)
    except Exception as e:
        print("Failed to load encoder:", e)
        raise

# Load autoencoder (optional)
if os.path.exists(AUTOENCODER_PATH):
    try:
        autoencoder = tf.keras.models.load_model(AUTOENCODER_PATH)
        autoencoder.trainable = False
        print("Loaded autoencoder from", AUTOENCODER_PATH)
    except Exception as e:
        autoencoder = None
        print("Could not load autoencoder (continuing without it):", e)

# Load classifier/pipeline (joblib pickle)
if os.path.exists(PIPELINE_PATH):
    try:
        pipeline = joblib.load(PIPELINE_PATH)
        print("Loaded pipeline from", PIPELINE_PATH)
    except Exception as e:
        print("Failed to load pipeline:", e)
        raise
else:
    raise FileNotFoundError(f"Classifier pipeline not found at {PIPELINE_PATH}")


# --- Import your preprocess helper ---
# This expects you have utils/preprocess.py with function preprocess_image(image_path: str) -> np.ndarray
try:
    from utils.preprocess import preprocess_image
except Exception as e:
    raise ImportError("Could not import preprocess_image from utils.preprocess. "
                      "Make sure utils/preprocess.py exists and defines preprocess_image(image_path).") from e


# --- Utility: convert numpy to python types for JSON ---
def to_py(x):
    if x is None:
        return None
    try:
        return float(np.array(x).astype(float).item())
    except Exception:
        try:
            return np.array(x).tolist()
        except Exception:
            return str(x)


# --- Root ---
@app.route("/", methods=["GET"])
def root():
    return jsonify({"message": "Signature Forgery Detection Flask Backend Running"})


# --- Inference endpoint ---
@app.route("/infer", methods=["POST"])
def infer():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No file field in request"}), 400

        file = request.files["file"]
        if file.filename == "":
            return jsonify({"error": "No file provided"}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Unsupported file extension"}), 400

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        # Preprocess -> should return np.ndarray shaped for encoder input:
        # e.g. (1, H, W, C) where H and W match encoder.
        img_np = preprocess_image(file_path)

        # --- Compute embedding from encoder ---
        # ensure dtype float32
        img_np = img_np.astype("float32")

        # embedding
        emb = encoder.predict(img_np)  # shape (1, emb_dim)
        if emb.ndim == 2:
            emb_input = emb
        else:
            emb_input = emb.reshape((emb.shape[0], -1))

        # --- reconstruction error (if autoencoder exists) ---
        recon_error = None
        if autoencoder is not None:
            try:
                recon = autoencoder.predict(img_np)
                # mean squared error across pixels (single scalar)
                recon_error = float(np.mean(np.square(img_np - recon)))
            except Exception as e:
                recon_error = None

        # --- classifier/pipeline outputs ---
        # many sklearn pipelines expect 2D arrays as input (n_samples, n_features)
        try:
            # decision_function may exist (gives signed score)
            if hasattr(pipeline, "decision_function"):
                oc_score = float(np.array(pipeline.decision_function(emb_input)).reshape(-1)[0])
            else:
                oc_score = None
        except Exception as e:
            oc_score = None

        try:
            # predict returns class labels; sometimes pipeline.predict returns [1] or [-1]
            raw_pred = pipeline.predict(emb_input)
            oc_pred = int(np.array(raw_pred).reshape(-1)[0])
        except Exception as e:
            oc_pred = None

        # fused score example: (you can change this logic)
        fused_score = None
        try:
            fused_score = (oc_score if oc_score is not None else 0.0) + (recon_error if recon_error is not None else 0.0)
        except Exception:
            fused_score = None

        final_label = None
        if oc_pred is not None:
            # common mapping: +1 -> genuine, -1 -> forged (adjust if your pipeline uses different)
            final_label = "genuine" if oc_pred == 1 else "forged"

        result = {
            "prediction": final_label,
            "prediction_raw": oc_pred,
            "score": to_py(oc_score),
            "reconstruction_error": to_py(recon_error),
            "fused_score": to_py(fused_score),
        }

        return jsonify(result)

    except Exception as e:
        tb = traceback.format_exc()
        # return error details (safe for dev; remove tb in production)
        return jsonify({"error": str(e), "trace": tb}), 500


# --- Run server ---
if __name__ == "__main__":
    # for development only
    app.run(host="0.0.0.0", port=5000, debug=True)
