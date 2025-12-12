# debug_inference.py
from pathlib import Path
from PIL import Image
import numpy as np
import json
import sys

# import your project's functions
try:
    from web_ui import pil_to_np   # preferred (your web UI's preprocessing)
except Exception:
    pil_to_np = None

try:
    from inference import get_prediction
except Exception as e:
    print("ERROR: could not import get_prediction from inference.py:", e)
    print("Make sure inference.py is in the same folder and defines get_prediction(arr).")
    sys.exit(1)

# fallback preprocessing (only used if web_ui.pil_to_np not available)
def fallback_pil_to_np(img: Image.Image):
    img = img.convert("RGB")
    # change size if your encoder expects different order/size
    img = img.resize((128, 64))   # (width, height) used earlier in UI
    arr = np.asarray(img).astype("float32") / 255.0
    # if model expects single channel, convert to 1-channel:
    if arr.shape[2] == 3:
        # convert to grayscale by average (or use proper conversion if training used one)
        arr = arr.mean(axis=2, keepdims=True)
    arr = np.expand_dims(arr, axis=0)  # (1,H,W,C) or (1,W,H,C) depending on your model
    return arr

def show_debug(path: Path):
    print("\n--- CHECKING:", path, "---")
    if not path.exists():
        print("MISSING:", path)
        # list parent contents
        p = path.parent
        if p.exists():
            print("Contents of", p)
            for i, f in enumerate(sorted(p.iterdir())):
                print(i, f.name)
        else:
            print("Parent folder does not exist:", p)
        return

    img = Image.open(path)
    if pil_to_np is not None:
        arr = pil_to_np(img)
    else:
        arr = fallback_pil_to_np(img)

    print("np shape:", arr.shape, "dtype:", arr.dtype, "min/max:", float(arr.min()), float(arr.max()))
    # call your inference function
    try:
        result = get_prediction(arr)
    except Exception as e:
        print("ERROR during get_prediction():", e)
        return
    print("RESULT JSON:")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    # edit these two to the correct folders on your machine if needed
    base = Path(r"C:\Users\HP\OneDrive\Desktop\5thDatasets\custom")
    print("base folder exists?", base.exists())

    # try to auto-find examples if the provided files are not present
    g_path = base / "test_genuine" / "001"  / "001_00.png"
    f_path = base / "test_forged"  / "001_forg"  / "001_forg_05.png"

    # If those specific files don't exist, list candidate files
    if not g_path.exists():
        print("Expected genuine example not found:", g_path)
        # find first file in test_genuine
        cand = list((base / "test_genuine").rglob("*.png"))[:5] if (base / "test_genuine").exists() else []
        print("Candidates genuine (up to 5):", [str(x) for x in cand])
        if cand:
            g_path = cand[0]
    if not f_path.exists():
        print("Expected forged example not found:", f_path)
        cand = list((base / "test_forged").rglob("*.png"))[:5] if (base / "test_forged").exists() else []
        print("Candidates forged (up to 5):", [str(x) for x in cand])
        if cand:
            f_path = cand[0]

    # finally run debug on whatever we have
    show_debug(g_path)
    show_debug(f_path)
