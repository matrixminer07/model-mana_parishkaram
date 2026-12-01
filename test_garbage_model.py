
from pathlib import Path
from ultralytics import YOLO
import numpy as np
import cv2
import csv
import random

# ----------------------------------
# 1. LOAD TRAINED MODEL
# ----------------------------------

MODEL_PATH = (
    "runs/detect/runs/garbage/garbage_clean_v1/"
    "weights/best.pt"
)

TEST_FOLDER = Path("test/images")
OUTPUT_FOLDER = Path("model_experiments")

model = YOLO(MODEL_PATH)

# ----------------------------------
# 2. SELECT TEST IMAGES
# ----------------------------------

image_files = [
    p for p in TEST_FOLDER.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp"]
]

if not image_files:
    raise FileNotFoundError("No test images found!")

# Reproducible sample of up to 20 images
random.seed(42)
selected_images = random.sample(
    image_files,
    min(20, len(image_files))
)

# ----------------------------------
# 3. TEST CONFIDENCE THRESHOLDS
# ----------------------------------

confidence_values = [0.15, 0.25, 0.35, 0.45, 0.55]

for conf in confidence_values:

    print(f"\nTesting confidence: {conf}")

    results = model.predict(
        source=[str(p) for p in selected_images],
        conf=conf,
        iou=0.45,
        imgsz=640,
        verbose=False
    )

    experiment_folder = OUTPUT_FOLDER / f"conf_{conf}"
    experiment_folder.mkdir(parents=True, exist_ok=True)

    csv_path = experiment_folder / "results.csv"

    with open(csv_path, "w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Image",
            "Garbage_Count",
            "Average_Confidence",
            "Estimated_Coverage_Percent"
        ])

        for result in results:

            image_name = Path(result.path).name

            height, width = result.orig_shape

            # Mask helps prevent overlapping boxes
            # from being counted multiple times.
            mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:

                coordinates = boxes.xyxy.cpu().numpy()
                scores = boxes.conf.cpu().numpy()

                for box in coordinates:

                    x1, y1, x2, y2 = map(int, box)

                    x1 = max(0, min(x1, width - 1))
                    x2 = max(0, min(x2, width))
                    y1 = max(0, min(y1, height - 1))
                    y2 = max(0, min(y2, height))

                    if x2 > x1 and y2 > y1:
                        mask[y1:y2, x1:x2] = 1

                garbage_count = len(boxes)
                average_confidence = float(np.mean(scores))

            else:

                garbage_count = 0
                average_confidence = 0.0

            coverage = (
                np.count_nonzero(mask) /
                (height * width)
            ) * 100

            # Save annotated image
            annotated_image = result.plot()

            cv2.imwrite(
                str(experiment_folder / image_name),
                annotated_image
            )

            writer.writerow([
                image_name,
                garbage_count,
                round(average_confidence, 4),
                round(coverage, 2)
            ])

            print(
                image_name,
                "| Objects:", garbage_count,
                "| Coverage:", round(coverage, 2), "%"
            )

print("\nALL EXPERIMENTS COMPLETED!")
print("Check the model_experiments folder.")
