"""
╔══════════════════════════════════════════════════╗
║   STEP 4 — Count Objects Per Frame               ║
╚══════════════════════════════════════════════════╝

What it does:
  Reads all detection JSONs from Step 3 and produces:
  • Console summary table (class breakdown, avg per frame)
  • CSV with per-frame counts broken down by class

Output:
  outputs/object_counts.csv

HOW TO RUN:
  ▶  F5 → "Step 4 — Count Objects"
  or
  ▶  Terminal → python src/step4_count_objects.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import csv
from collections import Counter
from tqdm import tqdm
from src.utils import load_json
from config import DETECTION_DIR, COUNT_CSV


def main():
    print("╔══════════════════════════════════════════╗")
    print("║   Step 4 — Count Objects Per Frame       ║")
    print("╚══════════════════════════════════════════╝\n")

    json_files = sorted(
        f for f in os.listdir(DETECTION_DIR)
        if f.endswith(".json") and f != "metadata.json"
    )
    if not json_files:
        print("❌  No detection JSONs found. Run step3 first.")
        return

    print(f"  Reading {len(json_files)} detection files...\n")

    rows            = []
    all_class_names = set()
    global_counter  = Counter()

    for jf in tqdm(json_files, desc="  Counting", unit="frame"):
        det = load_json(os.path.join(DETECTION_DIR, jf))
        class_counts = Counter(obj["name"] for obj in det["objects"])
        all_class_names.update(class_counts.keys())
        global_counter.update(class_counts)
        rows.append({
            "frame"        : det["frame"],
            "total_objects": det["count"],
            "counts"       : class_counts,
        })

    # ── Console summary ───────────────────────────────────────
    total_det = sum(r["total_objects"] for r in rows)
    print(f"\n  {'─'*42}")
    print(f"  {'Metric':<30} {'Value':>10}")
    print(f"  {'─'*42}")
    print(f"  {'Frames processed':<30} {len(rows):>10}")
    print(f"  {'Total detections':<30} {total_det:>10}")
    print(f"  {'Avg objects / frame':<30} {total_det/max(len(rows),1):>10.2f}")
    print(f"  {'─'*42}")
    print(f"\n  {'Class':<24} {'Count':>8}  {'% of total':>10}")
    print(f"  {'─'*42}")
    for cls, cnt in global_counter.most_common():
        pct = 100 * cnt / max(total_det, 1)
        print(f"  {cls:<24} {cnt:>8}  {pct:>9.1f}%")
    print(f"  {'─'*42}\n")

    # ── Write CSV ─────────────────────────────────────────────
    sorted_classes = sorted(all_class_names)
    with open(COUNT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "total_objects"] + sorted_classes)
        for r in rows:
            w.writerow(
                [r["frame"], r["total_objects"]] +
                [r["counts"].get(c, 0) for c in sorted_classes]
            )

    print(f"  ✅  Count report saved → {COUNT_CSV}")
    print(f"  Next → run  src/step5_frame_subtraction.py\n")


if __name__ == "__main__":
    main()
