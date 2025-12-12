# fix_and_compute_threshold.py
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, classification_report, confusion_matrix

CSV = "batch_results.csv"
OUT_CSV = "batch_results_fixed.csv"
TH_OUT = os.path.join("models", "best_thresh.npy")

if not os.path.exists(CSV):
    print("ERROR: batch_results.csv not found in current folder.")
    sys.exit(1)

df = pd.read_csv(CSV)
print("Loaded", CSV, "rows:", len(df))
print("Columns:", list(df.columns))

# Determine true label column
if "true_label" in df.columns:
    true_vals = df["true_label"].astype(str).str.strip()
else:
    # fallback: try 'file' column inference
    if "file" in df.columns:
        true_vals = df["file"].astype(str).apply(lambda p: "genuine" if "genu" in p.lower() else ("forged" if ("forg" in p.lower() or "fake" in p.lower()) else "unknown"))
        print("Inferred true labels from file paths.")
    else:
        print("No true_label or file column — cannot infer true labels.")
        sys.exit(1)

# Map textual labels -> numeric
def map_label(x):
    if pd.isna(x):
        return None
    s = str(x).strip().lower()
    if s in ("1","1.0","true","t","genuine","genu","real"):
        return 1
    if s in ("0","0.0","false","f","forged","forg","fake","fraud"):
        return 0
    return None

y_true = true_vals.map(map_label)
print("Mapped true label value counts (including None):")
print(y_true.value_counts(dropna=False))

# Find score column (we expect 'score' present)
score_col = None
for c in df.columns:
    if c.lower() in ("score","decision","score_value","decision_function"):
        score_col = c
        break

if score_col is None:
    # fallback: try prediction_raw if numeric and not only -1
    print("No explicit score column found. Attempting fallbacks.")
    if "prediction_raw" in df.columns:
        vals = df["prediction_raw"].unique()
        print("prediction_raw unique vals:", vals[:10])
        score_col = "prediction_raw"
    else:
        print("No score or prediction_raw column found. Cannot compute ROC.")
        sys.exit(1)

print("Using score column:", score_col)

# Build arrays (drop rows where true label is None or score missing)
mask = (~y_true.isna()) & (~df[score_col].isna())
y_true_arr = y_true[mask].astype(int).values
y_score_arr = df.loc[mask, score_col].astype(float).values

print("Using", len(y_true_arr), "rows for ROC (after dropping unknowns).")
if len(y_true_arr) == 0:
    print("No valid rows to compute metrics. Exiting.")
    sys.exit(1)

# Compute AUC and best threshold (tpr - fpr)
try:
    auc = roc_auc_score(y_true_arr, y_score_arr)
except Exception as e:
    print("Could not compute AUC:", e)
    auc = None

print("AUC:", auc)

fpr, tpr, thr = roc_curve(y_true_arr, y_score_arr)
best_idx = (tpr - fpr).argmax()
best_thr = float(thr[best_idx])
print("Best threshold (val) maximizing tpr - fpr:", best_thr)

# Predictions with best threshold
y_pred_thr = (y_score_arr >= best_thr).astype(int)
print("\nClassification report at best threshold:")
print(classification_report(y_true_arr, y_pred_thr, digits=4))
print("Confusion matrix:\n", confusion_matrix(y_true_arr, y_pred_thr))

# Save threshold
os.makedirs("models", exist_ok=True)
np.save(TH_OUT, np.array(best_thr))
print("Saved threshold to", TH_OUT)

# Write fixed CSV adding numeric true and pred_fixed
df["_true_num"] = y_true
# compute pred_fixed on full df where score available
df["_score_used"] = pd.to_numeric(df[score_col], errors="coerce")
df["pred_fixed"] = None
mask2 = ~df["_score_used"].isna()
df.loc[mask2, "pred_fixed"] = (df.loc[mask2, "_score_used"].astype(float) >= best_thr).astype(int)
df.to_csv(OUT_CSV, index=False)
print("Wrote corrected CSV to", OUT_CSV)
print("Counts pred_fixed value counts:")
print(df["pred_fixed"].value_counts(dropna=False))
