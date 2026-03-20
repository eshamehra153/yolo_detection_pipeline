"""
utils.py — Shared helper functions used across pipeline steps
==============================================================
"""

import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ── IoU & geometry ────────────────────────────────────────────

def box_iou(b1, b2):
    """Compute Intersection over Union between two boxes [x1,y1,x2,y2]."""
    ix1 = max(b1[0], b2[0]);  iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]);  iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def clip_box(box, W, H):
    """Clip box coordinates to frame bounds."""
    x1, y1, x2, y2 = [int(v) for v in box]
    return max(0, x1), max(0, y1), min(W, x2), min(H, y2)


# ── Diff mask ─────────────────────────────────────────────────

def compute_diff_mask(prev_np, curr_np, threshold):
    """Return boolean mask where max channel diff > threshold."""
    diff = np.abs(curr_np.astype(np.int16) - prev_np.astype(np.int16))
    return diff.max(axis=2) > threshold


def motion_ratio_in_box(mask, box, W, H):
    """Return fraction of bbox pixels that contain motion."""
    x1, y1, x2, y2 = clip_box(box, W, H)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    roi = mask[y1:y2, x1:x2]
    return float(roi.sum()) / max(roi.size, 1)


# ── Drawing ───────────────────────────────────────────────────

STATIC_COL  = (30,  200,  30)
DYNAMIC_COL = (255,  50,  50)
UNKNOWN_COL = (220, 200,   0)


def get_font(size=14):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def label_color(label):
    if label == "STATIC":
        return STATIC_COL
    elif label == "DYNAMIC":
        return DYNAMIC_COL
    return UNKNOWN_COL


def annotate_frame(frame_np, objects):
    """Draw bounding boxes + HUD on a frame. Returns annotated RGB numpy array."""
    img  = Image.fromarray(frame_np).convert("RGB")
    draw = ImageDraw.Draw(img)
    font = get_font(14)

    n_static = n_dynamic = n_unknown = 0

    for obj in objects:
        final_label = obj.get("final_label", "UNKNOWN")
        x1, y1, x2, y2 = [int(v) for v in obj["box"]]
        color = label_color(final_label)
        conf  = obj.get("conf", 0)
        iou   = obj.get("avg_iou", 0.0)
        name  = obj.get("name", "?")

        if final_label == "STATIC":
            n_static  += 1
        elif final_label == "DYNAMIC":
            n_dynamic += 1
        else:
            n_unknown += 1

        # Bounding box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        # Label tag background + text
        tag  = f"{name} {conf:.2f} | {final_label} IoU:{iou:.2f}"
        ty   = max(0, y1 - 18)
        draw.rectangle([x1, ty, x1 + 210, ty + 16], fill=color)
        draw.text((x1 + 3, ty + 1), tag, fill=(255, 255, 255), font=font)

    # HUD bar at top
    total = n_static + n_dynamic + n_unknown
    hud   = f"  Objects: {total}   Static: {n_static}   Dynamic: {n_dynamic}"
    draw.rectangle([0, 0, img.width, 22], fill=(0, 0, 0))
    draw.text((4, 3), hud, fill=(255, 255, 255), font=font)

    return np.array(img)


# ── JSON helpers ─────────────────────────────────────────────

def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_frame(path):
    return np.array(Image.open(path).convert("RGB"))


def save_frame(frame_np, path):
    Image.fromarray(frame_np).save(path)
