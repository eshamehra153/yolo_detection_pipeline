"""
╔══════════════════════════════════════════════════╗
║   STEP 2 — Crop End Credits                      ║
╚══════════════════════════════════════════════════╝

What it does:
  Calculates how many frames = CREDITS_TRIM_SEC and
  copies only the "real" frames to data/02_trimmed/

Output:
  data/02_trimmed/frame_00000.png  ...
  data/02_trimmed/metadata.json

HOW TO RUN:
  ▶  F5 → "Step 2 — Crop Credits"
  or
  ▶  Terminal → python src/step2_crop_credits.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import shutil
from tqdm import tqdm
from config import FRAMES_DIR, TRIMMED_DIR, CREDITS_TRIM_SEC


def main():
    print("╔══════════════════════════════════════════╗")
    print("║   Step 2 — Crop End Credits              ║")
    print("╚══════════════════════════════════════════╝\n")

    meta_path = os.path.join(FRAMES_DIR, "metadata.json")
    if not os.path.exists(meta_path):
        print("❌  metadata.json not found. Run step1 first.")
        return

    with open(meta_path) as f:
        meta = json.load(f)

    src_fps     = meta["src_fps"]
    total       = meta["total_frames"]
    trim_frames = int(CREDITS_TRIM_SEC * src_fps)
    keep        = max(1, total - trim_frames)

    print(f"  Total frames   : {total}")
    print(f"  Trimming last  : {CREDITS_TRIM_SEC}s  =  {trim_frames} frames")
    print(f"  Keeping        : {keep} frames\n")

    all_pngs = sorted(f for f in os.listdir(FRAMES_DIR) if f.endswith(".png"))
    to_copy  = all_pngs[:keep]

    print(f"  Copying → {TRIMMED_DIR}\n")
    for fname in tqdm(to_copy, desc="  Copying", unit="frame"):
        shutil.copy2(
            os.path.join(FRAMES_DIR, fname),
            os.path.join(TRIMMED_DIR, fname)
        )

    # Replace the entire copy loop with just this:
meta["total_frames_trimmed"] = keep
with open(os.path.join(FRAMES_DIR, "metadata.json"), "w") as f:
    json.dump(meta, f, indent=2)
print(f"\n  ✅  Will process {keep} frames (credits removed). No files to copy.")

    print(f"\n  ✅  {keep} frames saved (credits removed).")
    print(f"  Next → run  src/step3_yolo_detect.py\n")


if __name__ == "__main__":
    main()
