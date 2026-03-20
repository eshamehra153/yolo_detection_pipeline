"""
╔══════════════════════════════════════════════════╗
║   STEP 5 — Frame Subtraction                     ║
╚══════════════════════════════════════════════════╝

What it does:
  For each pair of consecutive frames, computes the
  absolute pixel-level difference (diff mask).

  For each YOLO bounding box, measures what fraction
  of its pixels have changed:
    ≥ DIFF_AREA_MIN_RATIO  →  "DYNAMIC"
    <  DIFF_AREA_MIN_RATIO  →  "STATIC_CANDIDATE"

  This is the first pass — Step 6 & 7 refine further.

Output:
  • Updates each detection JSON with:
      "motion_flag"   : "DYNAMIC" | "STATIC_CANDIDATE"
      "diff_ratio"    : float
  • Saves diff preview PNGs every 50 frames to:
      data/04_diffs/

HOW TO RUN:
  ▶  F5 → "Step 5 — Frame Subtraction"
  or
  ▶  Terminal → python src/step5_frame_subtraction.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from PIL import Image
from tqdm import tqdm
from src.utils import (load_frame, save_frame, load_json, save_json,
                       compute_diff_mask, motion_ratio_in_box)
from config import (TRIMMED_DIR, DETECTION_DIR, DIFF_DIR,
                    DIFF_PIXEL_THRESH, DIFF_AREA_MIN_RATIO)


def make_diff_preview(prev, curr, mask):
    """Side-by-side: prev | curr | red-heatmap."""
    H, W = prev.shape[:2]
    heat = np.zeros((H, W, 3), dtype=np.uint8)
    heat[mask, 0] = 255
    return np.concatenate([prev, curr, heat], axis=1)


def main():
    print("╔══════════════════════════════════════════╗")
    print("║   Step 5 — Frame Subtraction             ║")
    print("╚══════════════════════════════════════════╝\n")

    frames = sorted(f for f in os.listdir(TRIMMED_DIR) if f.endswith(".png"))
    if len(frames) < 2:
        print("❌  Need at least 2 frames. Run step1 & step2 first.")
        return

    import json
    with open(os.path.join(TRIMMED_DIR, "metadata.json")) as f:
        meta = json.load(f)
    W, H = meta["width"], meta["height"]

    print(f"  Frames          : {len(frames)}")
    print(f"  Pixel threshold : {DIFF_PIXEL_THRESH}")
    print(f"  Min bbox change : {DIFF_AREA_MIN_RATIO*100:.1f}%\n")

    prev_np = None

    for i, fname in enumerate(tqdm(frames, desc="  Subtracting", unit="frame")):
        curr_np   = load_frame(os.path.join(TRIMMED_DIR, fname))
        json_path = os.path.join(DETECTION_DIR, fname.replace(".png", ".json"))

        if not os.path.exists(json_path):
            prev_np = curr_np
            continue

        det = load_json(json_path)

        if prev_np is None:
            for obj in det["objects"]:
                obj["motion_flag"] = "UNKNOWN"
                obj["diff_ratio"]  = 0.0
        else:
            mask = compute_diff_mask(prev_np, curr_np, DIFF_PIXEL_THRESH)
            for obj in det["objects"]:
                ratio = motion_ratio_in_box(mask, obj["box"], W, H)
                obj["diff_ratio"]  = round(ratio, 4)
                obj["motion_flag"] = (
                    "DYNAMIC" if ratio >= DIFF_AREA_MIN_RATIO
                    else "STATIC_CANDIDATE"
                )

            # Save preview every 50 frames
            if i % 50 == 1:
                preview = make_diff_preview(prev_np, curr_np, mask)
                save_frame(preview,
                    os.path.join(DIFF_DIR, fname.replace(".png", "_diff.png")))

        save_json(det, json_path)
        prev_np = curr_np

    print(f"\n  ✅  Motion flags added to all detection JSONs.")
    print(f"  Diff previews (every 50 frames) → {DIFF_DIR}")
    print(f"  Next → run  src/step6_static_dynamic_union.py\n")


if __name__ == "__main__":
    main()
