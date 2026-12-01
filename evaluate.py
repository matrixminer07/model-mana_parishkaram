
from pathlib import Path
from ultralytics import YOLO

# Load your already-trained YOLO11 model
best_weights = Path(
    r"C:\Users\Tamagna Mondal\OneDrive\Desktop\garbage\runs\detect\runs\garbage_detection\weights\best.pt"
)

# Check whether the model exists
if not best_weights.exists():
    raise FileNotFoundError(
        f"Model not found: {best_weights}"
    )

model = YOLO(str(best_weights))

print("YOLO11 model loaded successfully!")

# Evaluate on test dataset
metrics = model.val(
    data="data.yaml",
    split="test"
)

print("\nMODEL EVALUATION")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
