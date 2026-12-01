
from pathlib import Path
import cv2
from ultralytics import YOLO

model = YOLO(
    "runs/detect/runs/garbage/garbage_clean_v1/weights/best.pt"
)

image_dir = Path("test/images")
label_dir = Path("test/labels")
output_dir = Path("annotation_comparison")

output_dir.mkdir(exist_ok=True)

image_files = sorted(image_dir.glob("*"))

# Inspect five images from the test dataset
selected_images = image_files[:5]

for image_path in selected_images:

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    h, w = image.shape[:2]
    gt_image = image.copy()

    label_path = label_dir / (image_path.stem + ".txt")

    # Draw ground-truth boxes in green
    if label_path.exists():

        for line in label_path.read_text().splitlines():

            values = line.split()

            if len(values) != 5:
                continue

            _, xc, yc, bw, bh = map(float, values)

            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            cv2.rectangle(
                gt_image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                gt_image,
                "GROUND TRUTH",
                (x1, max(20, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

    # Generate model predictions
    result = model.predict(
        source=image,
        imgsz=640,
        conf=0.15,
        iou=0.45,
        verbose=False
    )[0]

    pred_image = result.plot()

    # Resize both panels to the same dimensions
    pred_image = cv2.resize(
        pred_image, (w, h)
    )

    comparison = cv2.hconcat(
        [gt_image, pred_image]
    )

    cv2.imwrite(
        str(output_dir / image_path.name),
        comparison
    )

print("ANNOTATION COMPARISON COMPLETED")
print("Saved in:", output_dir)
