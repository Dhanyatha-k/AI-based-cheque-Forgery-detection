import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")

ENCODER_PATH = os.path.join(MODELS_DIR, "encoder.h5")
PIPELINE_PATH = os.path.join(MODELS_DIR, "classifier_pipeline.pkl")
