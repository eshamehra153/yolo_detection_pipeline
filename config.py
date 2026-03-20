"""
config.py — Central configuration for the entire pipeline
===========================================================
This is the ONLY file you need to edit before running.
All paths, thresholds, and model settings live here.
"""

import os

# ═══════════════════════════════════════════════════════════════
#  PATHS
# ═══════════════════════════════════════════════════════════════

# Input video — full path to your downloaded video
INPUT_VIDEO = r"C:\Users\mehra\Downloads\videoplayback.mp4"

# All intermediate data goes inside the 'data/' folder
BASE_DIR        = os.path.join(os.path.dirname(__file__), "data")
FRAMES_DIR      = os.path.join(BASE_DIR, "01_frames")          # raw extracted frames
TRIMMED_DIR     = os.path.join(BASE_DIR, "02_trimmed")         # after credits crop
DETECTION_DIR   = os.path.join(BASE_DIR, "03_detections")      # YOLO JSON per frame
DIFF_DIR        = os.path.join(BASE_DIR, "04_diffs")           # pixel diff previews
UNION_VIS_DIR   = os.path.join(BASE_DIR, "05_union_vis")       # union visualisations
ANNOTATED_DIR   = os.path.join(BASE_DIR, "06_annotated")       # final drawn frames

# Final outputs go to the 'outputs/' folder
OUTPUT_DIR      = os.path.join(os.path.dirname(__file__), "outputs")
OUTPUT_VIDEO    = os.path.join(OUTPUT_DIR, "annotated_video.mp4")
OUTPUT_CSV      = os.path.join(OUTPUT_DIR, "detection_report.csv")
COUNT_CSV       = os.path.join(OUTPUT_DIR, "object_counts.csv")

# ═══════════════════════════════════════════════════════════════
#  VIDEO SETTINGS
# ═══════════════════════════════════════════════════════════════
OUTPUT_FPS          = 8
CREDITS_TRIM_SEC    = 30        # seconds to cut from the END of video

# ═══════════════════════════════════════════════════════════════
#  YOLO SETTINGS
# ═══════════════════════════════════════════════════════════════
YOLO_MODEL          = "yolov8n.pt"   # downloads automatically on first run
CONF_THRESHOLD      = 0.30
IOU_THRESHOLD       = 0.45

# ═══════════════════════════════════════════════════════════════
#  STEP 5 — Frame Subtraction
# ═══════════════════════════════════════════════════════════════
DIFF_PIXEL_THRESH   = 25       # pixel intensity change to count as motion
DIFF_AREA_MIN_RATIO = 0.01     # min fraction of bbox area that must change

# ═══════════════════════════════════════════════════════════════
#  STEP 7 — Static / Dynamic Classification
# ═══════════════════════════════════════════════════════════════
OVERLAP_WINDOW      = 10       # sliding window: number of past frames to compare
STATIC_IOU_THRESH   = 0.85     # avg IoU >= this → confirmed STATIC


# ── Auto-create all directories on import ──────────────────────
for _d in [FRAMES_DIR, TRIMMED_DIR, DETECTION_DIR, DIFF_DIR,
           UNION_VIS_DIR, ANNOTATED_DIR, OUTPUT_DIR]:
    os.makedirs(_d, exist_ok=True)
# ── Direction Detection ───────────────────────────────────────
VEHICLE_CLASSES      = {"car", "truck", "bus", "motorcycle", "bicycle"}
DIRECTION_THRESHOLD  = 3      # min pixels of movement to count as moving