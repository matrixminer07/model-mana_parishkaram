from ultralytics import YOLO

if __name__ == "__main__":
    # Load pretrained YOLOv11 nano model
    model = YOLO("yolo11n.pt")

    # Train using your 'valid' and 'train' folders via data.yaml
    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,          # Safe default for local Windows GPUs/CPUs
        project="runs",
        name="manhole_detector"
    )

    # Evaluate on the 'test' split using the best trained weights
    best_model = YOLO("runs/manhole_detector/weights/best.pt")
    metrics = best_model.val(data="data.yaml", split="test")
