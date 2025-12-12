# train_binary_svm.py
import os
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img

# CHANGE if your dataset root is somewhere else
DATA_ROOT = "dataset_root"
ENCODER_PATH = "models/encoder.h5"
OUT_PIPE = "models/classifier_pipeline.pkl"
IMAGE_SIZE = (64,128)

def load_images_and_labels(root):
    X = []
    y = []
    for label_name, lbl in [("Genuine", 1), ("Forged", 0)]:
        folder = os.path.join(root, label_name)
        if not os.path.isdir(folder):
            print("Warning: folder missing:", folder)
            continue
        for fname in sorted(os.listdir(folder)):
            fp = os.path.join(folder, fname)
            try:
                img = load_img(fp, color_mode="grayscale", target_size=IMAGE_SIZE)
                arr = img_to_array(img).astype("float32") / 255.0
                X.append(arr)
                y.append(lbl)
            except Exception as e:
                # skip corrupt files
                continue
    X = np.array(X)
    y = np.array(y, dtype=int)
    return X, y

def get_embeddings(encoder, X):
    emb = encoder.predict(X, verbose=0)
    emb = emb.reshape((emb.shape[0], -1))
    return emb

def main():
    print("Loading encoder:", ENCODER_PATH)
    enc = load_model(ENCODER_PATH)
    enc.trainable = False

    print("Loading images from:", DATA_ROOT)
    Ximgs, y = load_images_and_labels(DATA_ROOT)
    print("Loaded images:", Ximgs.shape, "labels:", y.shape)

    if len(Ximgs) == 0:
        raise RuntimeError("No images loaded. Check DATA_ROOT path and Genuine/Forged folders.")

    print("Computing embeddings (this may take a bit)...")
    emb = get_embeddings(enc, Ximgs)
    print("Embeddings shape:", emb.shape)

    print("Training SVM pipeline (balanced classes)...")
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", probability=True, class_weight="balanced"))
    ])
    pipe.fit(emb, y)

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipe, OUT_PIPE)
    print("Saved pipeline to:", OUT_PIPE)

if __name__ == "__main__":
    main()
