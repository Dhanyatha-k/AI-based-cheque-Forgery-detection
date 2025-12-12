# analyze_fix_batch.py
import os, sys, json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score, classification_report, confusion_matrix

CSV = "batch_results.csv"   # file produced by your batch_test.py
OUT_CSV = "batch_results_fixed.csv"
TH_OUT = os.path.join("models","best_thresh.npy")

if not os.path.exists(CSV):
    print("ERROR: batch_results.csv not found in current folder.")
    sys.exit(1)

df = pd.read_csv(CSV)
print("Loaded", CSV, "rows:", len(df))
print("Columns:", list(df.columns))

# Try to detect true label column
if "true_label" in df.columns:
    true = df["true_label"].values
else:
    print("No 'true_label' column found. Attempting to infer from file paths.")
    # infer from path: if folder name contains 'genuine' treat as 1 else 0
    def infer_label(p):
        p = str(p).lower()
        if "genu" in p:
            return 1
        if "forg" in p or "fake" in p:
            return 0
        return None
    true = df.get("file", df.index.to_series()).apply(infer_label).values
    print("Inferred true label counts:", pd.Series(true).value_counts())

# Find prediction raw and score columns
pred_raw = None
score_col = None
for c in df.columns:
    if c.lower() in ("prediction_raw","pred_raw","raw"):
        pred_raw = c
    if c.lower() in ("score","decision","score_value"):
        score_col = c

print("Detected pred_raw column:", pred_raw)
print("Detected score column:", score_col)

# If pred_raw absent but textual prediction present, use that
if pred_raw is None and "prediction" in df.columns:
    print("Using textual 'prediction' column to build numeric pred_raw.")
    mapping = {}
    unique = df["prediction"].dropna().unique().tolist()
    print("Unique prediction texts:", unique)
    # map 'genuine'->1 else 0
    for u in unique:
        if str(u).lower().startswith("genu"):
            mapping[u] = 1
        elif str(u).lower().startswith("forg") or str(u).lower().startswith("fake"):
            mapping[u] = 0
    df["pred_raw_inferred"] = df["prediction"].map(mapping).astype("float").fillna(np.nan)
    pred_raw = "pred_raw_inferred"
    print("Mapping used:", mapping)

# Show value counts
if pred_raw:
    print("pred_raw unique & counts:\n", df[pred_raw].value_counts(dropna=False))

# If score_col not present but pred_raw is decision values from OCSVM, use pred_raw directly as score
if score_col is None and pred_raw is not None:
    # If pred_raw contains only -1/1 (OCSVM), create a score using decision function isn't available.
    # We'll treat pred_raw as numeric score if it's not pure {0,1}
    vals = df[pred_raw].dropna().unique()
    if set(vals) <= { -1, 1 }:
        print("pred_raw is OCSVM-style {-1,1}; using pred_raw as score (higher=1).")
        df["_score_for_roc"] = df[pred_raw].astype(float)
        score_col = "_score_for_roc"
    elif set(vals) <= {0,1}:
        print("pred_raw is binary {0,1}; we can still compute metrics, but we need scores for thresholding.")
        # fallback: use pred_raw as score
        df["_score_for_roc"] = df[pred_raw].astype(float)
        score_col = "_score_for_roc"
    else:
        print("pred_raw appears to be numeric decision values; using as score.")
        df["_score_for_roc"] = df[pred_raw].astype(float)
        score_col = "_score_for_roc"

print("Final score column used for ROC:", score_col)

# Build arrays for ROC if score_col exists
valid_idx = (~pd.isna(true))
y_true = np.array(true[valid_idx], dtype=int)
if score_col:
    y_score = df.loc[valid_idx, score_col].astype(float).values
    try:
        auc = roc_auc_score(y_true, y_score)
    except Exception as e:
        print("Could not compute AUC:", e)
        auc = None
    print("AUC (if available):", auc)
    # compute best threshold maximizing tpr - fpr
    fpr, tpr, thr = roc_curve(y_true, y_score)
    best_idx = (tpr - fpr).argmax()
    best_thr = float(thr[best_idx])
    print("Best threshold (val) maximizing tpr-fpr:", best_thr)
    # produce predicted labels using this threshold
    y_pred_thr = (y_score >= best_thr).astype(int)
    print("Classification report at best threshold:\n", classification_report(y_true, y_pred_thr, digits=4))
    print("Confusion matrix:\n", confusion_matrix(y_true, y_pred_thr))
    # Save threshold
    os.makedirs("models", exist_ok=True)
    np.save(TH_OUT, np.array(best_thr))
    print("Saved suggested threshold to", TH_OUT)
else:
    print("No numeric score column available; cannot compute ROC. Will compare predicted label vs true label directly.")
    if pred_raw:
        y_pred = df[pred_raw].astype(float).values[valid_idx]
        print("Classification report (using pred_raw as predicted label):\n", classification_report(y_true, y_pred, digits=4))
        print("Confusion matrix:\n", confusion_matrix(y_true, y_pred))

# produce corrected csv: add a 'pred_fixed' using threshold if possible
if score_col:
    df["pred_fixed"] = (df[score_col].astype(float) >= best_thr).astype(int)
else:
    if pred_raw:
        df["pred_fixed"] = df[pred_raw].astype(float)
    else:
        df["pred_fixed"] = None

df.to_csv(OUT_CSV, index=False)
print("Wrote corrected CSV to", OUT_CSV)
