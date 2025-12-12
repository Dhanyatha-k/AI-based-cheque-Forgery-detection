# extract_embeddings_keras.py (preprocess used when extracting embeddings)
import cv2
import numpy as np
import os

IMG_HEIGHT = 128
IMG_WIDTH  = 64

def preprocess_for_extraction(path):
    p = str(path)
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Cannot read {p}")
    # cv2.resize takes (width, height)
    img = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img = img.astype("float32") / 255.0
    x = np.expand_dims(img, axis=-1)
    x = np.expand_dims(x, axis=0)

    try:
        print(f"DEBUG_PREPROCESS: file={__file__} src={p} -> {x.shape}")
    except Exception:
        pass

    return x
