# test_predict.py
import joblib
from tensorflow.keras.models import load_model
from utils.preprocess import preprocess_image
import numpy as np

# Paths
ENC = "models/encoder.h5"
PL = "models/classifier_pipeline.pkl"

print("\nLoading encoder...")
encoder = load_model(ENC)
encoder.trainable = False
print("Encoder input shape:", encoder.input_shape)

print("\nLoading classifier pipeline...")
pipeline = joblib.load(PL)
print("Pipeline loaded:", pipeline)

# Choose any test image:
img_path = r"C:\Users\HP\OneDrive\Desktop\5thDatasets\custom\test_genuine\003\003_00.png"

print("\nPreprocessing image...")
img = preprocess_image(img_path)
print("Preprocessed image shape:", img.shape)

print("\nGenerating embedding...")
embedding = encoder.predict(img)
print("Embedding shape:", embedding.shape)

# Flatten embedding if needed
if len(embedding.shape) > 2:
    emb_flat = embedding.reshape(embedding.shape[0], -1)
else:
    emb_flat = embedding

print("Flattened embedding shape:", emb_flat.shape)

print("\nRunning classifier prediction...")
try:
    pred = pipeline.predict(emb_flat)
    print("Prediction:", pred)
except Exception as e:
    print("Prediction ERROR:", e)

try:
    if hasattr(pipeline, "decision_function"):
        score = pipeline.decision_function(emb_flat)
        print("Score:", score)
    else:
        print("No decision_function available")
except Exception as e:
    print("Score ERROR:", e)
