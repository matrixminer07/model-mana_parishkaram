"""
Run the final broken-footpath model on an image, a folder of images, or a video.

Usage:
    python predict.py photo.jpg
    python predict.py path/to/folder --conf 0.3
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent          # the damaged_foothpath folder
MODEL_PATH = BASE_DIR / "models" / "footpath_best.pt"  # final model (mAP50 ~0.41)
OUTPUT_DIR = BASE_DIR / "predictions"                  # results always saved here


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", help="image, folder, or video")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold (0.25-0.35 works well)")
    p.add_argument("--imgsz", type=int, default=640)
    args = p.parse_args()

    model = YOLO(str(MODEL_PATH))
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=str(OUTPUT_DIR),
        name="footpath",
        exist_ok=True,
    )

    for r in results:
        n = len(r.boxes)
        confs = [f"{float(c):.2f}" for c in r.boxes.conf]
        print(f"{r.path}: {n} damaged area(s) {confs if n else ''}")

    print(f"Annotated images saved in {OUTPUT_DIR / 'footpath'}")


if __name__ == "__main__":
    main()