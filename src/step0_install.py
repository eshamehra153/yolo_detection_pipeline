"""
╔══════════════════════════════════════════════════╗
║   STEP 0 — Install Dependencies                  ║
║   Run this ONCE before anything else             ║
╚══════════════════════════════════════════════════╝

HOW TO RUN:
    ▶  Press F5  (select "Step 0 — Install" config)
    or
    ▶  Terminal → python src/step0_install.py
"""

import subprocess
import sys


PACKAGES = [
    "ultralytics",       # YOLOv8n model
    "imageio[ffmpeg]",   # video read / write
    "Pillow",            # image drawing + text
    "numpy",             # array math
    "tqdm",              # progress bars
]


def main():
    print("╔══════════════════════════════════════════╗")
    print("║   Step 0 — Installing Dependencies       ║")
    print("╚══════════════════════════════════════════╝\n")

    for pkg in PACKAGES:
        print(f"  → Installing {pkg} ...", end=" ", flush=True)
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", pkg, "--quiet"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print("✅")
        else:
            print("❌  FAILED")
            print(f"     {result.stderr.strip()}")

    print("\n✅  All packages installed.")
    print("   Next → run  src/step1_load_video.py\n")


if __name__ == "__main__":
    main()
