# 🎬 YOLOv8n Object Detection Pipeline

Detects, classifies, and visualises **static vs dynamic objects** in a video
using YOLOv8n, frame subtraction, union analysis, and IoU-based overlap thresholding.

---

## 📁 Project Structure

```
yolo_detection_pipeline/
│
├── 📄 yolo_pipeline.code-workspace  ← Open THIS in VS Code
├── 📄 config.py                     ← All settings (edit before running)
├── 📄 run_pipeline.py               ← Run ALL steps in one go
│
├── 📂 src/                          ← Pipeline step scripts
│   ├── utils.py                     ← Shared helpers (IoU, drawing, diff)
│   ├── step0_install.py             ← Install packages
│   ├── step1_load_video.py          ← Extract frames from video
│   ├── step2_crop_credits.py        ← Trim end credits
│   ├── step3_yolo_detect.py         ← Run YOLOv8n on every frame
│   ├── step4_count_objects.py       ← Count & summarise detections
│   ├── step5_frame_subtraction.py   ← Pixel diff → motion flags
│   ├── step6_static_dynamic_union.py← Union of diff mask + bbox
│   └── step7_overlap_threshold.py   ← Final label + render video
│
├── 📂 data/                         ← Intermediate data (auto-created)
│   ├── 01_frames/                   ← Raw extracted PNGs
│   ├── 02_trimmed/                  ← After credits removed
│   ├── 03_detections/               ← YOLO JSON per frame
│   ├── 04_diffs/                    ← Pixel diff previews
│   ├── 05_union_vis/                ← Union visualisations
│   └── 06_annotated/                ← Final drawn frames
│
├── 📂 outputs/                      ← Final deliverables
│   ├── annotated_video.mp4          ← 🎬 30fps output video
│   ├── detection_report.csv         ← 📊 Per-object data + labels
│   └── object_counts.csv            ← 📊 Per-frame class counts
│
└── 📂 logs/                         ← (optional) log files
```

---

## 🚀 Quick Start

### 1. Open the workspace in VS Code
```
File → Open Workspace from File → yolo_pipeline.code-workspace
```

### 2. Install dependencies (once)
```bash
python src/step0_install.py
```

### 3A. Run steps one by one (recommended for first time)
```bash
python src/step1_load_video.py
python src/step2_crop_credits.py
python src/step3_yolo_detect.py
python src/step4_count_objects.py
python src/step5_frame_subtraction.py
python src/step6_static_dynamic_union.py
python src/step7_overlap_threshold.py
```

### 3B. Or run everything at once
```bash
python run_pipeline.py
```

### 3C. Or use VS Code Run & Debug (F5)
Each step has a launch config — pick from the dropdown in the Run panel.

---

## ⚙️ Configuration (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `INPUT_VIDEO` | your path | Path to your video file |
| `CREDITS_TRIM_SEC` | `30` | Seconds to cut from end |
| `YOLO_MODEL` | `yolov8n.pt` | Model — downloads automatically |
| `CONF_THRESHOLD` | `0.30` | YOLO detection confidence |
| `DIFF_PIXEL_THRESH` | `25` | Pixel intensity change = motion |
| `DIFF_AREA_MIN_RATIO` | `0.01` | Min % of bbox that must change |
| `OVERLAP_WINDOW` | `10` | Past frames used for IoU average |
| `STATIC_IOU_THRESH` | `0.85` | avg IoU ≥ this = **STATIC** |

---

## 🔍 How It Works

```
Video
 │
 ▼ Step 1 — Extract all frames as PNGs
 ▼ Step 2 — Drop last N seconds (credits)
 ▼ Step 3 — YOLOv8n detects objects per frame → JSON
 ▼ Step 4 — Count objects, print class breakdown, save CSV
 ▼ Step 5 — Pixel diff between consecutive frames
             → "DYNAMIC" if bbox pixels change enough
 ▼ Step 6 — Union of diff mask + bbox area
             → geometric confirmation of motion
 ▼ Step 7 — Sliding IoU window over past N frames
             → avg IoU ≥ 0.85 = STATIC (green box)
             → avg IoU <  0.85 = DYNAMIC (red box)
             → Render annotated MP4 + full CSV report
```

---

## 📊 Output Legend

| Colour | Label | Meaning |
|---|---|---|
| 🟢 Green box | `STATIC` | Object hasn't moved across frames |
| 🔴 Red box | `DYNAMIC` | Object is moving |
| 🟡 Yellow box | `UNKNOWN` | First frame, no history yet |
