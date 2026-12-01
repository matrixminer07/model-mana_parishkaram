
from pathlib import Path
from ultralytics import YOLO

# Load your best trained model
model_path = (
    "runs/detect/runs/garbage/garbage_clean_v1/"
    "weights/best.pt"
)

model = YOLO(model_path)

# Test dataset images
test_folder = Path("test/images")

# Output directory
output_folder = Path("prediction_tests")
output_folder.mkdir(exist_ok=True)

# Test different confidence thresholds
confidence_values = [0.15, 0.25, 0.35, 0.45, 0.55]

for conf in confidence_values:

    print(f"\nTesting confidence: {conf}")

    results = model.predict(
        source=str(test_folder),
        conf=conf,
        iou=0.45,
        imgsz=640,
        save=True,
        project=str(output_folder),
        name=f"conf_{conf}",
        exist_ok=True
    )

    total_detections = sum(
        len(result.boxes) for result in results
    )

    print("Total detections:", total_detections)

print("\nAll prediction experiments completed!")
