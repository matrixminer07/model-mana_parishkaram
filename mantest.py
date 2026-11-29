from ultralytics import YOLO

if __name__ == "__main__":
    # Point to the exact nested path where Ultralytics saved best.pt
    best_model = YOLO("runs/detect/runs/manhole_detector/weights/best.pt")

    # 1. Evaluate on the test split
    metrics = best_model.val(data="data.yaml", split="test")

    # 2. Run predictions on all images in your test folder and save visual results
    results = best_model.predict(
        source="test/images",
        conf=0.4,
        save=True
    )
