
from ultralytics import YOLO
from pathlib import Path
from datetime import datetime
import csv

# 1. Load trained YOLO model
MODEL_PATH = (
    "runs/detect/runs/garbage/"
    "garbage_clean_v1/weights/best.pt"
)

model = YOLO(MODEL_PATH)

# 2. Input folder
IMAGE_DIR = Path("test/images")

# 3. Output files
CSV_FILE = Path("garbage_severity_results.csv")
OUTPUT_DIR = Path("annotated_results")
OUTPUT_DIR.mkdir(exist_ok=True)

COLUMNS = [
    "timestamp",
    "image_name",
    "garbage_count",
    "severity"
]

# 4. Severity rules
def get_severity(count):

    if count == 0:
        return "NO GARBAGE DETECTED"
    elif count <= 2:
        return "LOW"
    elif count <= 5:
        return "MEDIUM"
    else:
        return "HIGH"


# 5. Find all images
image_files = []

for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp"]:
    image_files.extend(IMAGE_DIR.glob(ext))

image_files = sorted(image_files)

print("Total images found:", len(image_files))

# 6. Create CSV if necessary
if not CSV_FILE.exists():
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()

# 7. Process every image
with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:

    writer = csv.DictWriter(f, fieldnames=COLUMNS)

    for index, image_path in enumerate(image_files, start=1):

        try:
            result = model.predict(
                source=str(image_path),
                imgsz=640,
                conf=0.15,
                iou=0.45,
                verbose=False
            )[0]

            garbage_count = len(result.boxes)
            severity = get_severity(garbage_count)

            writer.writerow({
                "timestamp": datetime.now().strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "image_name": image_path.name,
                "garbage_count": garbage_count,
                "severity": severity
            })

            # Save annotated image
            result.save(
                filename=str(
                    OUTPUT_DIR / (image_path.stem + "_result.jpg")
                )
            )

            print(
                f"{index}/{len(image_files)} | "
                f"{image_path.name} | "
                f"Count: {garbage_count} | "
                f"Severity: {severity}"
            )

        except Exception as error:
            print("Error processing", image_path.name, error)

print("\n================================")
print("BATCH ANALYSIS COMPLETED")
print("Images processed:", len(image_files))
print("CSV:", CSV_FILE.resolve())
print("Annotated images:", OUTPUT_DIR.resolve())
print("================================")
