# debug_predict_verbose.py (only the preprocess + get_embedding parts)
import cv2
import numpy as np
from tensorflow.keras.models import load_model

IMG_HEIGHT = 128
IMG_WIDTH  = 64

def preprocess(path):
    p = str(path)
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Could not read image: {p}")

    # cv2.resize takes (width, height)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype("float32") / 255.0

    x = np.expand_dims(img, axis=-1)  # (H, W, 1)
    x = np.expand_dims(x, axis=0)     # (1, H, W, 1)

    try:
        print(f"DEBUG_PREPROCESS: file={__file__} src={p} -> {x.shape}")
    except Exception:
        pass

    return x

def get_embedding(path, encoder: 'tf.keras.Model'):
    x = preprocess(path)
    emb = encoder.predict(x)
    emb = np.asarray(emb).reshape((emb.shape[0], -1))
    return emb
