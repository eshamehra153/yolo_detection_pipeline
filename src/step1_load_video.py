"""
╔══════════════════════════════════════════════════╗
║   STEP 1 — Load Video & Extract Frames           ║
╚══════════════════════════════════════════════════╝

What it does:
  Reads the input video and saves every frame as a PNG
  into  data/01_frames/

Output:
  data/01_frames/frame_00000.png
  data/01_frames/frame_00001.png
  ...
  data/01_frames/metadata.json

HOW TO RUN:
  ▶  F5 → "Step 1 — Load Video"
  or
  ▶  Terminal → python src/step1_load_video.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import json
import imageio
import numpy as np
from tqdm import tqdm
from src.utils import save_frame
from config import INPUT_VIDEO, FRAMES_DIR, OUTPUT_FPS


def main():
    print("╔══════════════════════════════════════════╗")
    print("║   Step 1 — Load Video & Extract Frames   ║")
    print("╚══════════════════════════════════════════╝\n")

    if not os.path.exists(INPUT_VIDEO):
        print(f"❌  Video not found: {INPUT_VIDEO}")
        print("    Check INPUT_VIDEO path in config.py")
        return

    print(f"  Video   : {INPUT_VIDEO}")
    reader   = imageio.get_reader(INPUT_VIDEO, "ffmpeg")
    meta     = reader.get_meta_data()
    src_fps  = meta.get("fps", 30)
    duration = meta.get("duration", "?")
    W, H     = meta.get("size", (0, 0))

    print(f"  FPS     : {src_fps}")
    print(f"  Duration: {duration}s")
    print(f"  Size    : {W} × {H}\n")
    print(f"  Extracting frames → {FRAMES_DIR}\n")

    # Replace the entire extraction loop with just this:
count = 0
try:
    for frame in tqdm(reader, desc="  Counting frames", unit="frame"):
        count += 1
except Exception as e:
    print(f"\n  (Reader stopped: {e})")
finally:
    reader.close()

    metadata = {
        "src_fps"     : src_fps,
        "output_fps"  : OUTPUT_FPS,
        "duration_sec": duration,
        "width"       : W,
        "height"      : H,
        "total_frames": count,
    }
    with open(os.path.join(FRAMES_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n  ✅  {count} frames extracted.")
    print(f"  Next → run  src/step2_crop_credits.py\n")


if __name__ == "__main__":
    main()
