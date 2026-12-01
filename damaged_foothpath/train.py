"""
Train YOLOv8 to detect broken footpaths / walkways.

Setup:
    pip install ultralytics

Usage:
    python train.py                         # train with defaults
    python train.py --model yolov8s.pt --epochs 150 --batch 16
    python train.py --predict path/to/image_or_folder   # run inference with best weights
"""

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data.yaml", help="path to data.yaml")
    p.add_argument("--model", default="yolov8n.pt",
                   help="yolov8n/s/m/l/x.pt (n = fastest, s/m = better accuracy)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16, help="lower to 8 or 4 if you run out of GPU memory")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--project", default="runs/footpath")
    p.add_argument("--name", default="yolov8_broken_footpath")
    p.add_argument("--predict", default=None, help="image/folder/video to run inference on after training (or alone)")
    p.add_argument("--weights", default=None, help="weights to use for --predict (default: best.pt from last run)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold for prediction")
    return p.parse_args()


def train(args):
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = YOLO(args.model)  # pretrained COCO weights -> transfer learning

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        project=args.project,
        name=args.name,
        exist_ok=True,
        patience=25,          # early stopping if no improvement
        optimizer="auto",
        cos_lr=True,
        pretrained=True,
        seed=42,
        plots=True,
        # Augmentations suited for outdoor pavement images
        hsv_h=0.015,
        hsv_s=0.6,
        hsv_v=0.4,            # lighting changes (sun, shade, evening)
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0005,
        fliplr=0.5,
        flipud=0.0,           # footpaths are not upside down
        mosaic=1.0,
        mixup=0.1,
        close_mosaic=10,
    )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    print(f"\nBest weights: {best}")

    # Validate best model
    best_model = YOLO(str(best))
    metrics = best_model.val(data=args.data, imgsz=args.imgsz, device=device)
    print(f"mAP50:    {metrics.box.map50:.3f}")
    print(f"mAP50-95: {metrics.box.map:.3f}")
    print(f"Precision:{metrics.box.mp:.3f}  Recall: {metrics.box.mr:.3f}")

    # Export for deployment (ONNX works well with backends / mobile pipelines)
    best_model.export(format="onnx", imgsz=args.imgsz)
    return best


def predict(args, weights):
    model = YOLO(str(weights))
    model.predict(
        source=args.predict,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=args.project,
        name="predictions",
        exist_ok=True,
    )
    print(f"Predictions saved in {args.project}/predictions")


if __name__ == "__main__":
    args = parse_args()

    default_best = Path(args.project) / args.name / "weights" / "best.pt"

    if args.predict and args.weights:
        predict(args, args.weights)              # inference only, custom weights
    elif args.predict and default_best.exists():
        predict(args, default_best)              # inference only, last trained model
    else:
        best = train(args)
        if args.predict:
            predict(args, best)