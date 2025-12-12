# eval_scores.py
import os, glob
import numpy as np
from inference import get_embedding  # or the function you use to get embedding from image np
from inference import pipeline  # if your inference module exposes loaded pipeline
# if not, import same code you used in test_predict to load pipeline and encoder

from utils.preprocess import preprocess_image

def score_image(path):
    img_np = preprocess_image(path)   # returns (1,128,64,1)
    emb = get_embedding(img_np)       # returns (1,64)
    # flatten
    emb_flat = emb.reshape(emb.shape[0], -1)
    score = pipeline.decision_function(emb_flat)  # higher = more inlier
    pred = pipeline.predict(emb_flat)             # 1 or -1
    return float(score[0]), int(pred[0])

def batch_scores(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.png")))
    scores = []
    preds = []
    for f in files:
        s,p = score_image(f)
        scores.append(s)
        preds.append(p)
    return np.array(scores), np.array(preds)

if __name__ == "__main__":
    genuine_folder = r"C:\Users\HP\OneDrive\Desktop\5thDatasets\custom\test_genuine"
    forged_folder  = r"C:\Users\HP\OneDrive\Desktop\5thDatasets\custom\test_forged"

    g_scores, g_preds = batch_scores(genuine_folder)
    f_scores, f_preds = batch_scores(forged_folder)

    print("Genuine: n=", len(g_scores),
          "mean=", g_scores.mean(), "std=", g_scores.std(),
          "preds (genuine count)=", np.sum(g_preds==1))
    print("Forged:  n=", len(f_scores),
          "mean=", f_scores.mean(), "std=", f_scores.std(),
          "preds (genuine count)=", np.sum(f_preds==1))

    # show some examples
    print("Genuine scores (sorted):", np.sort(g_scores)[:5], "...", np.sort(g_scores)[-5:])
    print("Forged  scores (sorted):", np.sort(f_scores)[:5], "...", np.sort(f_scores)[-5:])
