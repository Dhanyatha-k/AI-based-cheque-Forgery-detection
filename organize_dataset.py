# organize_dataset.py
"""
Organize dataset into dataset_root/Genuine and dataset_root/Forged.

By default this script uses the FULL folder only (recommended).
Set USE_SOURCE = "TEST" to instead copy from test_genuine/test_forged.
It copies files (does not delete originals) and avoids overwriting by
adding a numeric suffix when necessary.
"""

import os
import shutil

# ===== EDIT THESE PATHS IF NEEDED =====
DATASET_ROOT = r"C:\Users\HP\OneDrive\Desktop\signature-backend\dataset_root"
SOURCE_ROOT  = r"C:\Users\HP\OneDrive\Desktop\5thDatasets\custom"
# =====================================

# Choose "FULL" (recommended) or "TEST"
USE_SOURCE = "FULL"   # "FULL" or "TEST"

G_OUT = os.path.join(DATASET_ROOT, "Genuine")
F_OUT = os.path.join(DATASET_ROOT, "Forged")
os.makedirs(G_OUT, exist_ok=True)
os.makedirs(F_OUT, exist_ok=True)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}

def copy_files_from_folder(folder_path, dest_folder):
    copied = 0
    if not os.path.isdir(folder_path):
        return copied
    for root, _, files in os.walk(folder_path):
        for f in files:
            if os.path.splitext(f)[1].lower() in IMG_EXTS:
                src = os.path.join(root, f)
                # create a destination filename; avoid collisions
                dst_name = f
                dst = os.path.join(dest_folder, dst_name)
                if os.path.exists(dst):
                    base, ext = os.path.splitext(dst_name)
                    i = 1
                    while True:
                        newname = f"{base}_{i}{ext}"
                        dst = os.path.join(dest_folder, newname)
                        if not os.path.exists(dst):
                            dst_name = newname
                            break
                        i += 1
                try:
                    shutil.copy2(src, dst)
                    copied += 1
                except Exception as e:
                    print(f"Warning: failed to copy {src} -> {dst}: {e}")
    return copied

def main():
    total_g = 0
    total_f = 0

    print(f"USE_SOURCE = {USE_SOURCE}. DATASET_ROOT = {DATASET_ROOT}")
    # If using TEST source, copy test_genuine and test_forged
    if USE_SOURCE.upper() == "TEST":
        tg = os.path.join(SOURCE_ROOT, "test_genuine")
        tf = os.path.join(SOURCE_ROOT, "test_forged")
        print("Copying from test_genuine ->", tg)
        total_g += copy_files_from_folder(tg, G_OUT)
        print("Copying from test_forged ->", tf)
        total_f += copy_files_from_folder(tf, F_OUT)
    else:
        print("Skipping test_genuine/test_forged because USE_SOURCE != 'TEST'")

    # If using FULL, scan only the FULL folder and decide per-subfolder
    if USE_SOURCE.upper() == "FULL":
        full_folder = os.path.join(SOURCE_ROOT, "full")
        print("Scanning FULL folder:", full_folder)
        if os.path.isdir(full_folder):
            entries = sorted(os.listdir(full_folder))
            if not entries:
                print("FULL folder exists but is empty.")
            for entry in entries:
                sub = os.path.join(full_folder, entry)
                if not os.path.isdir(sub):
                    continue
                name_lower = entry.lower()
                # Heuristic: folder names that contain 'forg' or 'fake' are treated as forged
                if "forg" in name_lower or "fake" in name_lower:
                    copied = copy_files_from_folder(sub, F_OUT)
                    total_f += copied
                    print(f"  {entry} -> Forged ({copied} files)")
                else:
                    copied = copy_files_from_folder(sub, G_OUT)
                    total_g += copied
                    print(f"  {entry} -> Genuine ({copied} files)")
        else:
            print("FULL folder not found; skipping FULL scanning.")
    else:
        print("Skipping FULL folder because USE_SOURCE != 'FULL'")

    print("\nDONE.")
    print(f"Total copied to Genuine: {total_g}")
    print(f"Total copied to Forged:  {total_f}")

if __name__ == "__main__":
    main()
