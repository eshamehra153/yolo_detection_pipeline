"""
╔══════════════════════════════════════════════════╗
║   STEP 7 — Overlap Threshold & Final Output      ║
╚══════════════════════════════════════════════════╝

What it does:
  For every detected object, computes the average IoU
  of its bounding box against the SAME class in the
  previous OVERLAP_WINDOW frames.

  avg IoU ≥ STATIC_IOU_THRESH  →  ✅ STATIC   (green box)
  avg IoU <  STATIC_IOU_THRESH  →  🔴 DYNAMIC  (red box)

  Renders all annotated frames into a final MP4 video
  and writes the full CSV detection report.

Output:
  outputs/annotated_video.mp4     ← 30fps annotated video
  outputs/detection_report.csv    ← full per-object data
  data/06_annotated/              ← individual annotated PNGs

HOW TO RUN:
  ▶  F5 → "Step 7 — Final Classification"
  or
  ▶  Terminal → python src/step7_overlap_threshold.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import csv
import json
import numpy as np
from collections import defaultdict, deque
from PIL import Image
from tqdm import tqdm
import imageio

from src.utils import (load_frame, save_frame, load_json, save_json,
                       box_iou, annotate_frame)
from config import (TRIMMED_DIR, DETECTION_DIR, ANNOTATED_DIR,
                    OUTPUT_VIDEO, OUTPUT_CSV, OUTPUT_FPS,
                    OVERLAP_WINDOW, STATIC_IOU_THRESH)


def main():
    print("╔══════════════════════════════════════════╗")
    print("║   Step 7 — Overlap Threshold & Output    ║")
    print("╚══════════════════════════════════════════╝\n")

    frames = sorted(f for f in os.listdir(TRIMMED_DIR) if f.endswith(".png"))
    if not frames:
        print("❌  No trimmed frames. Run step2 first.")
        return

    print(f"  Frames          : {len(frames)}")
    print(f"  IoU window      : {OVERLAP_WINDOW} past frames per class")
    print(f"  Static threshold: avg IoU ≥ {STATIC_IOU_THRESH}\n")

    # Sliding history per class
    history  = defaultdict(lambda: deque(maxlen=OVERLAP_WINDOW))
    csv_rows = []

    print("  Phase 1/2 — Classifying objects and annotating frames...\n")

    for fi, fname in enumerate(tqdm(frames, desc="  Classifying", unit="frame")):
        frame_np  = load_frame(os.path.join(TRIMMED_DIR, fname))
        json_path = os.path.join(DETECTION_DIR, fname.replace(".png", ".json"))

        if not os.path.exists(json_path):
            save_frame(frame_np, os.path.join(ANNOTATED_DIR, fname))
            continue

        det = load_json(json_path)

        for obj in det["objects"]:
            box  = obj["box"]
            name = obj["name"]

            past = list(history[name])
            avg_iou = float(np.mean([box_iou(box, pb) for pb in past])) \
                      if past else 0.0

            # Decision: combine union_flag with IoU
            prev_flag   = obj.get("union_flag", obj.get("motion_flag", "UNKNOWN"))
            final_label = (
                "STATIC"  if avg_iou >= STATIC_IOU_THRESH else
                "DYNAMIC"
            )
            # If both diff steps agree it's dynamic AND IoU is low → definitely dynamic
            if prev_flag == "DYNAMIC" and avg_iou < STATIC_IOU_THRESH:
                final_label = "DYNAMIC"

            obj["avg_iou"]     = round(avg_iou, 4)
            obj["final_label"] = final_label
            history[name].append(box)

            csv_rows.append({
                "frame_idx"   : fi,
                "frame_file"  : fname,
                "object_count": det["count"],
                "name"        : name,
                "conf"        : obj["conf"],
                "x1": int(box[0]), "y1": int(box[1]),
                "x2": int(box[2]), "y2": int(box[3]),
                "diff_ratio"  : obj.get("diff_ratio", ""),
                "union_ratio" : obj.get("union_motion_ratio", ""),
                "avg_iou"     : round(avg_iou, 4),
                "final_label" : final_label,
            })

        save_json(det, json_path)

        # Annotate and save frame
        annotated = annotate_frame(frame_np, det["objects"])
        save_frame(annotated, os.path.join(ANNOTATED_DIR, fname))

    # ── Write CSV ─────────────────────────────────────────────
    print(f"\n  Writing CSV → {OUTPUT_CSV}")
    fields = ["frame_idx","frame_file","object_count","name","conf",
              "x1","y1","x2","y2","diff_ratio","union_ratio",
              "avg_iou","final_label"]
    with open(OUTPUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)
    print(f"  ✅  {len(csv_rows)} rows written.")

    # ── Encode video ──────────────────────────────────────────
    annotated_pngs = sorted(
        f for f in os.listdir(ANNOTATED_DIR) if f.endswith(".png")
    )
    print(f"\n  Phase 2/2 — Encoding {len(annotated_pngs)} frames → {OUTPUT_VIDEO}\n")

    writer = imageio.get_writer(
        OUTPUT_VIDEO, fps=OUTPUT_FPS,
        codec="libx264", quality=7, macro_block_size=None
    )
    for af in tqdm(annotated_pngs, desc="  Encoding", unit="frame"):
        frame = load_frame(os.path.join(ANNOTATED_DIR, af))
        writer.append_data(frame)
    writer.close()

    # ── Summary ───────────────────────────────────────────────
    n_static  = sum(1 for r in csv_rows if r["final_label"] == "STATIC")
    n_dynamic = sum(1 for r in csv_rows if r["final_label"] == "DYNAMIC")

    print(f"""
  ╔══════════════════════════════════════════╗
  ║   ✅  PIPELINE COMPLETE!                 ║
  ╠══════════════════════════════════════════╣
  ║  Total detections : {len(csv_rows):<21}║
  ║  Static objects   : {n_static:<21}║
  ║  Dynamic objects  : {n_dynamic:<21}║
  ╠══════════════════════════════════════════╣
  ║  🎬 Annotated video → annotated_video.mp4║
  ║  📊 CSV report    → detection_report.csv ║
  ╚══════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()
