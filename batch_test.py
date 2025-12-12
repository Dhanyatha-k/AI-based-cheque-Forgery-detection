# batch_test.py
import requests
from pathlib import Path
import csv
import argparse
import time
import sys

# ---------------------------
# Config (edit paths if needed)
# ---------------------------
# Default dataset folders (update these to your real dataset paths if different)
DEFAULT_GENUINE_DIR = r"C:\Users\HP\OneDrive\Desktop\5thDatasets\custom\test_genuine"
DEFAULT_FORGED_DIR  = r"C:\Users\HP\OneDrive\Desktop\5thDatasets\custom\test_forged"

# Flask inference endpoint (make sure your flask server is running)
DEFAULT_BASE_URL = "http://127.0.0.1:5000"
INFER_ENDPOINT = "/infer"

# Which extensions count as images
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}

# Output CSV
OUTPUT_CSV = "batch_results.csv"

# ---------------------------
# Helpers
# ---------------------------
def find_images(folder: Path):
    """Return list of image file paths (strings) found under `folder` recursively."""
    p = Path(folder)
    if not p.exists():
        print(f"Folder not found: {p}")
        return []
    images = [str(f) for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS]
    images.sort()
    return images

def post_infer(url_base: str, image_path: str, timeout=30):
    """Post file to /infer and return parsed JSON (or raise)."""
    url = url_base.rstrip("/") + INFER_ENDPOINT
    with open(image_path, "rb") as fh:
        files = {"file": (Path(image_path).name, fh, "application/octet-stream")}
        resp = requests.post(url, files=files, timeout=timeout)
    resp.raise_for_status()
    return resp.json()

def normalize_pred(resp_json):
    """Return standardized fields from response JSON safely."""
    # Attempt to extract prediction, raw, score, reconstruction_error, fused_score
    pred = resp_json.get("prediction") if isinstance(resp_json, dict) else None
    pred_raw = resp_json.get("prediction_raw") if isinstance(resp_json, dict) else None
    score = resp_json.get("score") if isinstance(resp_json, dict) else None
    recon = resp_json.get("reconstruction_error") if isinstance(resp_json, dict) else None
    fused = resp_json.get("fused_score") if isinstance(resp_json, dict) else None
    return pred, pred_raw, score, recon, fused

# ---------------------------
# Main
# ---------------------------
def main(genuine_dir, forged_dir, base_url, out_csv):
    genuine_images = find_images(Path(genuine_dir))
    forged_images  = find_images(Path(forged_dir))

    print(f"Found {len(genuine_images)} genuine images, {len(forged_images)} forged images.")
    if len(genuine_images) + len(forged_images) == 0:
        print("No images found — check your paths. Exiting.")
        return

    rows = []
    counts = {"genuine_total":0, "forged_total":0, "genuine_correct":0, "forged_correct":0, "errors":0}
    start = time.time()

    # Helper to run through a list and append results
    def process_list(images, true_label):
        for img in images:
            row = {
                "file": img,
                "true_label": true_label,
                "prediction": None,
                "prediction_raw": None,
                "score": None,
                "reconstruction_error": None,
                "fused_score": None,
                "error": None
            }
            try:
                resp = post_infer(base_url, img)
                pred, pred_raw, score, recon, fused = normalize_pred(resp)
                row.update({
                    "prediction": pred,
                    "prediction_raw": pred_raw,
                    "score": score,
                    "reconstruction_error": recon,
                    "fused_score": fused
                })
                # decide correctness
                if true_label == "genuine":
                    counts["genuine_total"] += 1
                    # interpret numeric raw if present or textual label
                    if pred == "genuine" or pred_raw == 1:
                        counts["genuine_correct"] += 1
                else:
                    counts["forged_total"] += 1
                    if pred == "forged" or pred_raw == -1:
                        counts["forged_correct"] += 1

            except Exception as e:
                row["error"] = str(e)
                counts["errors"] += 1

            rows.append(row)

    # Process genuine then forged
    process_list(genuine_images, "genuine")
    process_list(forged_images, "forged")

    elapsed = time.time() - start

    # Save CSV
    fieldnames = ["file","true_label","prediction","prediction_raw","score","reconstruction_error","fused_score","error"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # Summary print
    print("\n--- Summary ---")
    total_tested = len(rows)
    print("Total tested:", total_tested)
    print(f"Genuine: {counts['genuine_total']}  (correct: {counts['genuine_correct']})")
    print(f"Forged:  {counts['forged_total']}  (correct: {counts['forged_correct']})")
    if counts['genuine_total'] > 0:
        print("Genuine accuracy: {:.2%}".format(counts['genuine_correct']/counts['genuine_total']))
    if counts['forged_total'] > 0:
        print("Forged accuracy: {:.2%}".format(counts['forged_correct']/counts['forged_total']))
    print("Errors (requests / processing):", counts["errors"])
    print("CSV written to:", out_csv)
    print("Time elapsed (s): {:.2f}".format(elapsed))

# ---------------------------
# CLI
# ---------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch test signatures by calling Flask /infer endpoint.")
    parser.add_argument("--genuine", type=str, default=DEFAULT_GENUINE_DIR, help="Folder containing genuine test images")
    parser.add_argument("--forged", type=str,  default=DEFAULT_FORGED_DIR,  help="Folder containing forged test images")
    parser.add_argument("--url",    type=str,  default=DEFAULT_BASE_URL,   help="Base URL of running Flask server (no trailing path)")
    parser.add_argument("--out",    type=str,  default=OUTPUT_CSV,         help="Output CSV filename")
    args = parser.parse_args()

    try:
        main(args.genuine, args.forged, args.url, args.out)
    except KeyboardInterrupt:
        print("Interrupted by user, exiting.")
        sys.exit(1)
