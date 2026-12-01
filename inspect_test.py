
from ultralytics import YOLO
from pathlib import Path

model = YOLO(
    "runs/detect/runs/garbage/garbage_clean_v1/weights/best.pt"
)

test_images = Path("test/images")

output = model.predict(
    source=str(test_images),
    imgsz=640,
    conf=0.15,
    iou=0.45,
    save=True,
    save_conf=True,
    project="runs/test_inspection",
    name="predictions",
    exist_ok=True
)

print("TEST PREDICTIONS COMPLETED")
print("Images processed:", len(output))
print("Saved in: runs/test_inspection/predictions")
