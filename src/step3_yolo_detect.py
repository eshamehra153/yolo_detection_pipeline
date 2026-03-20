"""
╔══════════════════════════════════════════════════╗
║   STEP 3 — YOLOv8n Object Detection              ║
╚══════════════════════════════════════════════════╝

What it does:
  Runs YOLOv8n on every trimmed frame. Saves detection
  results as JSON files (one per frame).
  The model downloads automatically on first run (~6 MB).

Output:
  data/03_detections/frame_00000.json
  data/03_detections/frame_00001.json
  ...

JSON schema per frame:
  {
    "frame"  : "frame_00000.png",
    "count"  : 3,
    "objects": [
      { "name": "car", "conf": 0.91, "box": [x1,y1,x2,y2] },
      ...
    ]
  }

HOW TO RUN:
  ▶  F5 → "Step 3 — YOLO Detect"
  or
  ▶  Terminal → python src/step3_yolo_detect.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO
from src.utils import load_frame, save_json
from config import (TRIMMED_DIR, DETECTION_DIR,
                    YOLO_MODEL, CONF_THRESHOLD, IOU_THRESHOLD)


def main():
    print("╔══════════════════════════════════════════╗")
    print("║   Step 3 — YOLOv8n Object Detection      ║")
    print("╚══════════════════════════════════════════╝\n")

    frames = sorted(f for f in os.listdir(TRIMMED_DIR) if f.endswith(".png"))
    if not frames:
        print("❌  No trimmed frames found. Run step2 first.")
        return

    print(f"  Model      : {YOLO_MODEL}  (auto-downloads if needed)")
    print(f"  Confidence : {CONF_THRESHOLD}")
    print(f"  NMS IoU    : {IOU_THRESHOLD}")
    print(f"  Frames     : {len(frames)}\n")

    model = YOLO(YOLO_MODEL)

    for fname in tqdm(frames, desc="  Detecting", unit="frame"):
        frame_np = load_frame(os.path.join(TRIMMED_DIR, fname))
        results  = model.predict(
            source  = frame_np,
            conf    = CONF_THRESHOLD,
            iou     = IOU_THRESHOLD,
            verbose = False
        )[0]

        boxes  = results.boxes.xyxy.cpu().numpy().tolist()
        confs  = results.boxes.conf.cpu().numpy().tolist()
        clsids = results.boxes.cls.cpu().numpy().astype(int).tolist()
        names  = [results.names[c] for c in clsids]

        detection = {
            "frame"  : fname,
            "count"  : len(boxes),
            "objects": [
                {
                    "name": names[i],
                    "conf": round(confs[i], 4),
                    "box" : [round(v, 1) for v in boxes[i]]
                }
                for i in range(len(boxes))
            ]
        }

        json_file = fname.replace(".png", ".json")
        save_json(detection, os.path.join(DETECTION_DIR, json_file))

    # Copy metadata
    meta_src = os.path.join(TRIMMED_DIR, "metadata.json")
    meta_dst = os.path.join(DETECTION_DIR, "metadata.json")
    if os.path.exists(meta_src):
        import shutil
        shutil.copy2(meta_src, meta_dst)

    print(f"\n  ✅  Detection JSONs saved → {DETECTION_DIR}")
    print(f"  Next → run  src/step4_count_objects.py\n")


if __name__ == "__main__":
    main()
