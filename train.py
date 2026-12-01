
from ultralytics import YOLO
from pathlib import Path
import torch

# Dataset configuration
DATA = "data.yaml"

# Load pretrained YOLO11 Nano
model = YOLO("yolo11n.pt")

# Train
results = model.train(
    data=DATA,
    epochs=100,
    imgsz=640,
    batch=8,
    patience=20,
    optimizer="AdamW",
    lr0=0.001,
    name="garbage_clean_v1",
    project="runs/garbage",
    device=0 if torch.cuda.is_available() else "cpu",
    workers=2,
    plots=True,
    save=True,
    pretrained=True
)

# Locate best weights
best_weights = Path(model.trainer.save_dir) / "weights" / "best.pt"

print("\nTraining completed!")
print("Best model:", best_weights)
print("GPU available:", torch.cuda.is_available())

# Validate on test dataset
best_model = YOLO(str(best_weights))

metrics = best_model.val(
    data=DATA,
    split="test"
)

print("\nFINAL TEST RESULTS")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
