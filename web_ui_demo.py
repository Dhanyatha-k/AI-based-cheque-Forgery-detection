# web_ui_demo.py  -- lightweight demo server (no model required)
from flask import Flask, request, render_template, redirect, url_for, flash
from pathlib import Path
import random, time

app = Flask(__name__)
app.secret_key = "dev-secret-demo"

UPLOAD_DIR = Path("temp_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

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

    # fake prediction result for demo purposes
    # choose a random 'genuine' or 'forged' and create plausible numbers
    pred_label = random.choice(["genuine", "forged"])
    prob = round(random.uniform(0.6, 0.99) if pred_label=="genuine" else random.uniform(0.01, 0.4), 4)
    rec_err = round(random.uniform(0.001, 0.02), 6)
    fused = round((prob + (1 - rec_err))/2, 6)
    fake = {
        "prediction": pred_label,
        "prediction_raw": 0 if pred_label=="genuine" else 1,
        "score": prob,
        "reconstruction_error": rec_err,
        "fused_score": fused,
    }
    # small artificial delay to look realistic
    time.sleep(0.4)
    return render_template("result.html", result=fake, filename=f.filename)

if __name__ == "__main__":
    # run on localhost:5000
    app.run(host="0.0.0.0", port=5000, debug=True)
