"""
Waterlogging detection - YOLOv8 training script.

Expected folder layout (same folder as this file):
    train/images, train/labels
    valid/images, valid/labels
    test/images,  test/labels
    data.yaml

Install:
    pip install ultralytics pyyaml

Run:
    python water.py
"""

from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

# ----------------------------- CONFIG ---------------------------------
ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data.yaml"

MODEL_WEIGHTS = "yolov8s.pt"   # n = fastest, s = good balance, m/l = more accurate
EPOCHS = 80
IMG_SIZE = 640
BATCH = 16                     # lower to 8 or 4 if you hit CUDA out-of-memory; -1 = auto
PATIENCE = 20                  # early stopping: stop if no improvement for N epochs
WORKERS = 4                    # set to 0 on Windows if you get dataloader errors
PROJECT = ROOT / "runs"
RUN_NAME = "waterlogging_yolov8"
# -----------------------------------------------------------------------


def build_data_yaml() -> Path:
    """
    Roboflow-style data.yaml files often contain relative paths like
    '../train/images' that break depending on where you run the script.
    This writes a fixed copy with absolute paths and uses it for training.
    """
    with open(DATA_YAML, "r") as f:
        cfg = yaml.safe_load(f)

    cfg["path"] = str(ROOT)
    cfg["train"] = "train/images"
    cfg["val"] = "valid/images"
    if (ROOT / "test" / "images").exists():
        cfg["test"] = "test/images"

    fixed = ROOT / "data_fixed.yaml"
    with open(fixed, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"Classes ({cfg.get('nc', len(cfg['names']))}): {cfg['names']}")
    return fixed


def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {'GPU ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")

    data_path = build_data_yaml()

    # 1) Load a pretrained model (transfer learning)
    model = YOLO(MODEL_WEIGHTS)

    # 2) Train
    model.train(
        data=str(data_path),
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=device,
        workers=WORKERS,
        patience=PATIENCE,
        project=str(PROJECT),
        name=RUN_NAME,
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        cos_lr=True,
        amp=True,              # mixed precision (faster on GPU)
        cache=False,           # set True if you have enough RAM for faster epochs
        plots=True,            # saves loss curves, confusion matrix, PR curves
        # Augmentation (useful for varied weather / lighting / camera angles)
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
    )

    # 3) Load the best checkpoint and evaluate
    best_path = PROJECT / RUN_NAME / "weights" / "best.pt"
    best = YOLO(str(best_path))

    print("\n--- Validation metrics ---")
    val = best.val(data=str(data_path), split="val", device=device)
    print(f"mAP50: {val.box.map50:.3f} | mAP50-95: {val.box.map:.3f} "
          f"| Precision: {val.box.mp:.3f} | Recall: {val.box.mr:.3f}")

    if (ROOT / "test" / "images").exists():
        print("\n--- Test metrics ---")
        test = best.val(data=str(data_path), split="test", device=device)
        print(f"mAP50: {test.box.map50:.3f} | mAP50-95: {test.box.map:.3f}")

        # 4) Save sample predictions on the test images
        best.predict(
            source=str(ROOT / "test" / "images"),
            conf=0.25,
            save=True,
            project=str(PROJECT),
            name=f"{RUN_NAME}_test_predictions",
            exist_ok=True,
            device=device,
        )

    # 5) Optional export for deployment (uncomment what you need)
    # best.export(format="onnx")      # ONNX
    # best.export(format="tflite")    # mobile / edge devices

    print(f"\nDone. Best weights: {best_path}")


if __name__ == "__main__":
    main()