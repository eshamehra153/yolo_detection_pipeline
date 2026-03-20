"""
run_pipeline.py — Streaming pipeline with direction detection
==============================================================
Streams every frame directly through all 7 steps in memory.
No frames are saved to disk — only the final video + CSV.

Detects:
  • Object class (car, truck, bus, etc.)
  • Static vs Dynamic
  • INCOMING vs OUTGOING direction

HOW TO RUN:
  ▶  Terminal → py -3.13 run_pipeline.py
"""

import sys
import os
import csv
import time
import numpy as np
import imageio
from collections import defaultdict, deque
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(__file__))

from config import (
    INPUT_VIDEO, OUTPUT_VIDEO, OUTPUT_CSV, OUTPUT_FPS,
    CREDITS_TRIM_SEC, YOLO_MODEL, CONF_THRESHOLD, IOU_THRESHOLD,
    DIFF_PIXEL_THRESH, DIFF_AREA_MIN_RATIO,
    OVERLAP_WINDOW, STATIC_IOU_THRESH, OUTPUT_DIR
)

# ═══════════════════════════════════════════════════════════════
#  DIRECTION SETTINGS
# ═══════════════════════════════════════════════════════════════
VEHICLE_CLASSES     = {"car", "truck", "bus", "motorcycle", "bicycle", "van"}
DIRECTION_THRESHOLD = 3
FRAME_STEP          = 3     # process every 3rd frame to speed things up

# ═══════════════════════════════════════════════════════════════
#  COLOURS  (R, G, B)
# ═══════════════════════════════════════════════════════════════
COL_STATIC      = (30,  200,  30)
COL_DYNAMIC     = (255, 140,   0)
COL_INCOMING    = (255,  50,  50)
COL_OUTGOING    = (50,  150, 255)
COL_STATIONARY  = (200, 200, 200)
COL_UNKNOWN     = (220, 220,   0)


# ───────────────────────────────────────────────────────────────
#  HELPERS
# ───────────────────────────────────────────────────────────────

def get_font(size=14):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def box_iou(b1, b2):
    ix1 = max(b1[0], b2[0]);  iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]);  iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def compute_diff_mask(prev, curr, threshold):
    diff = np.abs(curr.astype(np.int16) - prev.astype(np.int16))
    return diff.max(axis=2) > threshold


def motion_ratio(mask, box, W, H):
    x1 = max(0, int(box[0]));  y1 = max(0, int(box[1]))
    x2 = min(W, int(box[2]));  y2 = min(H, int(box[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = mask[y1:y2, x1:x2]
    return float(roi.sum()) / max(roi.size, 1)


def union_ratio(mask, box, W, H):
    x1 = max(0, int(box[0]));  y1 = max(0, int(box[1]))
    x2 = min(W, int(box[2]));  y2 = min(H, int(box[3]))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    bm = np.zeros((H, W), dtype=bool)
    bm[y1:y2, x1:x2] = True
    union = mask | bm
    return float((mask & union).sum()) / max(union.sum(), 1)


def get_direction(box, past_boxes, name):
    if len(past_boxes) < 3 or name not in VEHICLE_CLASSES:
        return "UNKNOWN"
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    pb = past_boxes[-1]
    prev_cx = (pb[0] + pb[2]) / 2
    prev_cy = (pb[1] + pb[3]) / 2
    dx = cx - prev_cx
    dy = cy - prev_cy
    if abs(dy) >= abs(dx):
        if   dy >  DIRECTION_THRESHOLD: return "INCOMING"
        elif dy < -DIRECTION_THRESHOLD: return "OUTGOING"
        else:                           return "STATIONARY"
    else:
        if   dx >  DIRECTION_THRESHOLD: return "INCOMING"
        elif dx < -DIRECTION_THRESHOLD: return "OUTGOING"
        else:                           return "STATIONARY"


def direction_color(direction):
    return {
        "INCOMING"   : COL_INCOMING,
        "OUTGOING"   : COL_OUTGOING,
        "STATIONARY" : COL_STATIONARY,
    }.get(direction, COL_UNKNOWN)


def annotate(frame_np, objects, fi, frame_counts):
    img     = Image.fromarray(frame_np).convert("RGB")
    draw    = ImageDraw.Draw(img)
    font    = get_font(14)
    font_sm = get_font(12)
    font_lg = get_font(20)

    for obj in objects:
        name        = obj["name"]
        conf        = obj["conf"]
        final_label = obj.get("final_label", "UNKNOWN")
        direction   = obj.get("direction",   "UNKNOWN")
        x1, y1, x2, y2 = [int(v) for v in obj["box"]]

        if name in VEHICLE_CLASSES:
            box_color = direction_color(direction)
        else:
            box_color = COL_STATIC if final_label == "STATIC" else COL_DYNAMIC

        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=2)

        tag = (f"{name} {conf:.2f} | {direction}"
               if name in VEHICLE_CLASSES
               else f"{name} {conf:.2f} | {final_label}")

        ty = max(0, y1 - 17)
        draw.rectangle([x1, ty, x1 + len(tag) * 7 + 6, ty + 16], fill=box_color)
        draw.text((x1 + 3, ty + 1), tag, fill=(255, 255, 255), font=font_sm)

        if name in VEHICLE_CLASSES and direction in ("INCOMING", "OUTGOING"):
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            arrow = "▼" if direction == "INCOMING" else "▲"
            draw.text((cx - 8, cy - 10), arrow, fill=box_color, font=font_lg)

    # HUD bar
    incoming = frame_counts.get("INCOMING", 0)
    outgoing = frame_counts.get("OUTGOING", 0)
    total    = sum(frame_counts.values())
    hud = (f"  Frame: {fi:05d}  |  Vehicles: {total}  |  "
           f"▼ Incoming: {incoming}   ▲ Outgoing: {outgoing}")
    draw.rectangle([0, 0, img.width, 24], fill=(0, 0, 0))
    draw.text((6, 4), hud, fill=(255, 255, 255), font=font)

    # Legend
    legend = [
        ("▼ INCOMING",   COL_INCOMING),
        ("▲ OUTGOING",   COL_OUTGOING),
        ("● STATIONARY", COL_STATIONARY),
        ("■ STATIC OBJ", COL_STATIC),
        ("■ DYNAMIC OBJ",COL_DYNAMIC),
    ]
    lx = img.width - 165
    for i, (txt, col) in enumerate(legend):
        ly = 30 + i * 20
        draw.rectangle([lx - 2, ly, lx + 160, ly + 17], fill=(0, 0, 0))
        draw.text((lx, ly + 1), txt, fill=col, font=font_sm)

    return np.array(img)


# ───────────────────────────────────────────────────────────────
#  MAIN PIPELINE
# ───────────────────────────────────────────────────────────────

def main():
    t_start = time.time()

    print("╔══════════════════════════════════════════════════╗")
    print("║  YOLOv8n Pipeline — Vehicle Direction Detection  ║")
    print("╚══════════════════════════════════════════════════╝\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load model
    print("  Loading YOLOv8n model...")
    model = YOLO(YOLO_MODEL)
    print("  ✅ Model ready\n")

    # Open video
    print(f"  Opening: {INPUT_VIDEO}")
    reader   = imageio.get_reader(INPUT_VIDEO, "ffmpeg")
    meta     = reader.get_meta_data()
    src_fps  = float(meta.get("fps", 25))
    duration = float(str(meta.get("duration", 0)))
    W, H     = meta.get("size", (640, 360))
    total    = int(src_fps * duration)
    trim_at  = max(1, total - int(CREDITS_TRIM_SEC * src_fps))

    print(f"  FPS      : {src_fps}")
    print(f"  Duration : {duration:.1f}s")
    print(f"  Size     : {W} × {H}")
    print(f"  Frames   : {total:,}  →  processing {trim_at:,} "
          f"(every {FRAME_STEP}rd frame, trimming last {CREDITS_TRIM_SEC}s)\n")

    # State
    history        = defaultdict(lambda: deque(maxlen=OVERLAP_WINDOW))
    csv_rows       = []
    prev_np        = None
    fi             = 0
    processed      = 0
    total_incoming = 0
    total_outgoing = 0

    writer = imageio.get_writer(
        OUTPUT_VIDEO, fps=OUTPUT_FPS,
        codec="libx264", quality=7, macro_block_size=None
    )

    print("  Processing frames...\n")

    # Main loop
    for raw_frame in tqdm(reader, total=trim_at, desc="  Detecting", unit="frame"):
        if fi >= trim_at:
            break

        # Skip frames for speed — still update prev_np for diff accuracy
        if fi % FRAME_STEP != 0:
            prev_np = np.array(raw_frame)
            fi += 1
            continue

        curr_np = np.array(raw_frame)

        # Step 3 — YOLO
        results = model.predict(
            source=curr_np, conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD, verbose=False
        )[0]
        boxes  = results.boxes.xyxy.cpu().numpy().tolist()
        confs  = results.boxes.conf.cpu().numpy().tolist()
        names  = [results.names[int(c)]
                  for c in results.boxes.cls.cpu().numpy()]
        objects = [
            {"name": names[i], "conf": round(confs[i], 4),
             "box": [round(v, 1) for v in boxes[i]]}
            for i in range(len(boxes))
        ]

        # Steps 5 & 6 — diff + union
        if prev_np is not None:
            mask = compute_diff_mask(prev_np, curr_np, DIFF_PIXEL_THRESH)
            for obj in objects:
                dr = motion_ratio(mask, obj["box"], W, H)
                ur = union_ratio(mask,  obj["box"], W, H)
                obj["diff_ratio"]         = round(dr, 4)
                obj["union_motion_ratio"] = round(ur, 4)
                obj["motion_flag"] = "DYNAMIC" if dr >= DIFF_AREA_MIN_RATIO \
                                     else "STATIC_CANDIDATE"
                obj["union_flag"]  = "DYNAMIC" if ur >= DIFF_AREA_MIN_RATIO \
                                     else "STATIC_CANDIDATE"
        else:
            for obj in objects:
                obj["diff_ratio"] = obj["union_motion_ratio"] = 0.0
                obj["motion_flag"] = obj["union_flag"] = "UNKNOWN"

        # Step 7 — IoU + direction
        frame_counts = defaultdict(int)

        for obj in objects:
            box  = obj["box"]
            name = obj["name"]
            past = list(history[name])

            avg_iou = float(np.mean([box_iou(box, pb) for pb in past])) \
                      if past else 0.0

            final_label = "STATIC" if avg_iou >= STATIC_IOU_THRESH else "DYNAMIC"
            direction   = get_direction(box, past, name)

            obj["avg_iou"]     = round(avg_iou, 4)
            obj["final_label"] = final_label
            obj["direction"]   = direction

            history[name].append(box)

            if name in VEHICLE_CLASSES:
                frame_counts[direction] += 1
                if direction == "INCOMING": total_incoming += 1
                if direction == "OUTGOING": total_outgoing += 1

            csv_rows.append({
                "frame_idx"  : fi,
                "name"       : name,
                "conf"       : obj["conf"],
                "x1"         : int(box[0]), "y1": int(box[1]),
                "x2"         : int(box[2]), "y2": int(box[3]),
                "diff_ratio" : obj["diff_ratio"],
                "union_ratio": obj["union_motion_ratio"],
                "avg_iou"    : round(avg_iou, 4),
                "final_label": final_label,
                "direction"  : direction,
            })

        # Annotate & write frame
        annotated = annotate(curr_np, objects, fi, frame_counts)
        writer.append_data(annotated)

        prev_np = curr_np
        fi += 1
        processed += 1

    reader.close()
    writer.close()

    # Write CSV
    fields = ["frame_idx","name","conf","x1","y1","x2","y2",
              "diff_ratio","union_ratio","avg_iou","final_label","direction"]
    with open(OUTPUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(csv_rows)

    # Summary
    elapsed   = time.time() - t_start
    n_static  = sum(1 for r in csv_rows if r["final_label"] == "STATIC")
    n_dynamic = sum(1 for r in csv_rows if r["final_label"] == "DYNAMIC")

    print(f"""
  ╔══════════════════════════════════════════════════╗
  ║   ✅  PIPELINE COMPLETE!                         ║
  ╠══════════════════════════════════════════════════╣
  ║  Time taken          : {elapsed/60:.1f} min              ║
  ║  Frames processed    : {processed:<26}║
  ║  Total detections    : {len(csv_rows):<26}║
  ╠══════════════════════════════════════════════════╣
  ║  Static objects      : {n_static:<26}║
  ║  Dynamic objects     : {n_dynamic:<26}║
  ╠══════════════════════════════════════════════════╣
  ║  ▼ Incoming vehicles : {total_incoming:<26}║
  ║  ▲ Outgoing vehicles : {total_outgoing:<26}║
  ╠══════════════════════════════════════════════════╣
  ║  🎬  outputs/annotated_video.mp4                 ║
  ║  📊  outputs/detection_report.csv                ║
  ╚══════════════════════════════════════════════════╝
""")


if __name__ == "__main__":
    main()