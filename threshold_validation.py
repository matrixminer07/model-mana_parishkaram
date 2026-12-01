
from ultralytics import YOLO
import csv

# Load your trained model
model = YOLO(
    "runs/detect/runs/garbage/garbage_clean_v1/weights/best.pt"
)

# Test different confidence thresholds
thresholds = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55, 0.60
]

results_data = []

print("\nSTARTING CONFIDENCE THRESHOLD TESTING")
print("=" * 60)

for conf in thresholds:

    print(f"\nTesting confidence threshold: {conf}")

    metrics = model.val(
        data="data.yaml",
        split="val",
        imgsz=640,
        conf=conf,
        iou=0.45,
        plots=True,
        project="runs/threshold_analysis",
        name=f"conf_{conf:.2f}",
        exist_ok=True
    )

    precision = metrics.box.mp
    recall = metrics.box.mr
    map50 = metrics.box.map50
    map5095 = metrics.box.map

    # F1 score balances precision and recall
    if precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0

    results_data.append([
        conf,
        precision,
        recall,
        f1,
        map50,
        map5095
    ])

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"mAP50:     {map50:.4f}")
    print(f"mAP50-95:  {map5095:.4f}")

# Save comparison results
with open(
    "threshold_validation_results.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "Confidence",
        "Precision",
        "Recall",
        "F1 Score",
        "mAP50",
        "mAP50-95"
    ])

    writer.writerows(results_data)

# Find threshold with highest F1 score
best_result = max(results_data, key=lambda x: x[3])

print("\n" + "=" * 60)
print("THRESHOLD TESTING COMPLETED")
print("=" * 60)

print(f"Best threshold by F1: {best_result[0]}")
print(f"Precision: {best_result[1]:.4f}")
print(f"Recall: {best_result[2]:.4f}")
print(f"F1 Score: {best_result[3]:.4f}")

print("\nResults saved to threshold_validation_results.csv")
