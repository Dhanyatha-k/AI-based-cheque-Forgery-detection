# web_ui.py
from flask import Flask, request, render_template, redirect, url_for, flash
from pathlib import Path
import numpy as np
from PIL import Image

# Import your inference function that you already use
# It should accept a numpy array (1,H,W,C) and return a dict {"prediction","score",...}
from inference import get_prediction

app = Flask(__name__)
app.secret_key = "dev-secret"

UPLOAD_DIR = Path("temp_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

# Adjust this to match your encoder input if needed (I use 128x64 as example)
def pil_to_np(img):
    """
    Convert PIL image → numpy array with shape (1,128,64,1)
    matching the model's expected input shape.
    """
    img = img.convert("L")            # convert to grayscale (1 channel)
    img = img.resize((64, 128))       # width=64, height=128  (IMPORTANT!)
    
    arr = np.asarray(img).astype("float32") / 255.0  # shape = (128, 64)

    arr = np.expand_dims(arr, axis=-1)   # shape = (128, 64, 1)
    arr = np.expand_dims(arr, axis=0)    # shape = (1, 128, 64, 1)

    return arr


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        flash("No file part")
        return redirect(url_for("index"))
    f = request.files["file"]
    if f.filename == "":
        flash("No selected file")
        return redirect(url_for("index"))

    save_path = UPLOAD_DIR / f.filename
    f.save(save_path)

    try:
        # Pass the saved file path directly to inference.get_prediction.
        # inference.get_prediction handles preprocessing internally now.
        result = get_prediction(str(save_path))
    except Exception as e:
        # show a helpful error back in the UI
        result = {"error": str(e)}

    return render_template("result.html", result=result, filename=f.filename)
