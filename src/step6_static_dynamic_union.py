"""
╔══════════════════════════════════════════════════╗
║   STEP 6 — Union of Diff Mask & Bounding Box     ║
╚══════════════════════════════════════════════════╝

What it does:
  Takes the diff mask from Step 5 and each YOLO bounding
  box and computes the UNION of both regions.

  Motion pixels ÷ Union area  →  union_motion_ratio
    ≥ DIFF_AREA_MIN_RATIO  →  "DYNAMIC"
    <  DIFF_AREA_MIN_RATIO  →  "STATIC_CANDIDATE"

  Union gives a geometric view: even if only part of
  the diff falls inside the bbox, we still count it.

Output:
  • Updates each detection JSON with:
      "union_motion_ratio" : float
      "union_flag"         : "DYNAMIC" | "STATIC_CANDIDATE"
  • Saves visualisation PNGs every 50 frames to:
      data/05_union_vis/

HOW TO RUN:
  ▶  F5 → "Step 6 — Union Analysis"
  or
  ▶  Terminal → python src/step6_static_dynamic_union.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm
from src.utils import (load_frame, save_json, load_json,
                       compute_diff_mask, clip_box, get_font)
from config import (TRIMMED_DIR, DETECTION_DIR, UNION_VIS_DIR,
                    DIFF_PIXEL_THRESH, DIFF_AREA_MIN_RATIO)


def union_motion_ratio(diff_mask, box, H, W):
    """Fraction of (diff ∪ bbox) area that has motion pixels."""
    x1, y1, x2, y2 = clip_box(box, W, H)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    box_mask      = np.zeros((H, W), dtype=bool)
    box_mask[y1:y2, x1:x2] = True
    union         = diff_mask | box_mask
    motion_in_union = diff_mask & union
    return float(motion_in_union.sum()) / max(union.sum(), 1)


def draw_union_vis(frame_np, diff_mask, objects):
    """Overlay diff heatmap + colour-coded boxes."""
    img  = Image.fromarray(frame_np).convert("RGBA")
    ovl  = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ovl)
    font = get_font(13)

    # Diff heatmap (sub-sampled for speed)
    H, W = diff_mask.shape
    ys, xs = np.where(diff_mask)
    for y, x in zip(ys[::4], xs[::4]):
        draw.rectangle([int(x), int(y), int(x)+3, int(y)+3],
                       fill=(255, 0, 0, 55))

    for obj in objects:
        flag = obj.get("union_flag", "UNKNOWN")
        x1, y1, x2, y2 = [int(v) for v in obj["box"]]
        color = (30, 200, 30, 220) if flag == "STATIC_CANDIDATE" \
                else (255, 60, 60, 220)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        tag = f"{obj['name']} [{flag[:3]}] {obj.get('union_motion_ratio',0):.2f}"
        draw.text((x1 + 2, y1 + 2), tag, fill=color, font=font)

    return np.array(Image.alpha_composite(img, ovl).convert("RGB"))


def main():
    print("╔══════════════════════════════════════════╗")
    print("║   Step 6 — Union of Diff Mask & BBox     ║")
    print("╚══════════════════════════════════════════╝\n")

    frames = sorted(f for f in os.listdir(TRIMMED_DIR) if f.endswith(".png"))
    if not frames:
        print("❌  No trimmed frames. Run step2 first.")
        return

    with open(os.path.join(TRIMMED_DIR, "metadata.json")) as f:
        meta = json.load(f)
    W, H = meta["width"], meta["height"]

    print(f"  Frames : {len(frames)}\n")
    prev_np = None

    for i, fname in enumerate(tqdm(frames, desc="  Union analysis", unit="frame")):
        curr_np   = load_frame(os.path.join(TRIMMED_DIR, fname))
        json_path = os.path.join(DETECTION_DIR, fname.replace(".png", ".json"))

        if not os.path.exists(json_path):
            prev_np = curr_np
            continue

        det = load_json(json_path)

        if prev_np is None:
            for obj in det["objects"]:
                obj["union_motion_ratio"] = 0.0
                obj["union_flag"]         = "UNKNOWN"
        else:
            mask = compute_diff_mask(prev_np, curr_np, DIFF_PIXEL_THRESH)
            for obj in det["objects"]:
                ratio = union_motion_ratio(mask, obj["box"], H, W)
                obj["union_motion_ratio"] = round(ratio, 4)
                obj["union_flag"] = (
                    "DYNAMIC" if ratio >= DIFF_AREA_MIN_RATIO
                    else "STATIC_CANDIDATE"
                )

            if i % 50 == 1:
                vis = draw_union_vis(curr_np, mask, det["objects"])
                from src.utils import save_frame
                save_frame(vis, os.path.join(
                    UNION_VIS_DIR, fname.replace(".png", "_union.png")))

        save_json(det, json_path)
        prev_np = curr_np

    print(f"\n  ✅  Union flags added to all detection JSONs.")
    print(f"  Union visualisations (every 50 frames) → {UNION_VIS_DIR}")
    print(f"  Next → run  src/step7_overlap_threshold.py\n")


if __name__ == "__main__":
    main()
