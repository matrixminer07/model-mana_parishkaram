
from ultralytics import YOLO
from pathlib import Path
import csv

model = YOLO(
    "runs/detect/runs/garbage/garbage_clean_v1/weights/best.pt"
)

# Choose ONE image from your test folder
image_path = r"C:\Users\Tamagna Mondal\OneDrive\Desktop\garbage\test\images\rifiuti-16_jpg.rf.bf1ba53b4f8529a42944275858f26569.jpg"
thresholds = [0.25, 0.45]

with open("threshold_comparison.csv", "w", newline="") as f:

    writer = csv.writer(f)
    writer.writerow([
        "Confidence",
        "Detected Objects",
        "Average Confidence"
    ])

    for conf in thresholds:

        result = model.predict(
            source=image_path,
            conf=conf,
            iou=0.45,
            imgsz=640,
            save=True,
            project="same_image_comparison",
            name=f"conf_{conf}",
            exist_ok=True
        )[0]

        boxes = result.boxes

        count = len(boxes)

        avg_conf = (
            float(boxes.conf.mean())
            if count > 0 else 0
        )

        writer.writerow([
            conf,
            count,
            round(avg_conf, 3)
        ])

        print(
            f"Threshold: {conf} | "
            f"Objects: {count} | "
            f"Average confidence: {avg_conf:.3f}"
        )

print("Comparison completed!")
