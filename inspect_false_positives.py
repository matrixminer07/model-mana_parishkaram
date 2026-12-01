
from ultralytics import YOLO
from pathlib import Path
import cv2

model = YOLO(
    "runs/detect/runs/garbage/garbage_clean_v1/weights/best.pt"
)

results = model.predict(
    source="test/images",
    imgsz=640,
    conf=0.15,
    iou=0.45,
    stream=True,
    verbose=False
)

output_dir = Path("false_positive_review")
output_dir.mkdir(exist_ok=True)

saved = 0

for result in results:
    image_path = Path(result.path)
    label_path = Path(
        str(image_path)
        .replace("images", "labels")
        .rsplit(".", 1)[0] + ".txt"
    )

    if not label_path.exists():
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]

    ground_truth = []

    for line in label_path.read_text().splitlines():
        values = line.split()

        if len(values) != 5:
            continue

        _, xc, yc, bw, bh = map(float, values)

        x1 = (xc - bw / 2) * width
        y1 = (yc - bh / 2) * height
        x2 = (xc + bw / 2) * width
        y2 = (yc + bh / 2) * height

        ground_truth.append([x1, y1, x2, y2])

    false_positive_count = 0

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

        best_iou = 0.0

        for gx1, gy1, gx2, gy2 in ground_truth:
            ix1 = max(x1, gx1)
            iy1 = max(y1, gy1)
            ix2 = min(x2, gx2)
            iy2 = min(y2, gy2)

            intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)

            area1 = max(0, x2 - x1) * max(0, y2 - y1)
            area2 = max(0, gx2 - gx1) * max(0, gy2 - gy1)

            union = area1 + area2 - intersection

            iou = intersection / union if union > 0 else 0

            best_iou = max(best_iou, iou)

        if best_iou < 0.45:
            false_positive_count += 1

    if false_positive_count > 0:
        annotated = result.plot()

        filename = image_path.stem + ".jpg"

        cv2.imwrite(
            str(output_dir / filename),
            annotated
        )

        saved += 1

print("FALSE POSITIVE REVIEW COMPLETED")
print("Images containing unmatched predictions:", saved)
print("Review folder:", output_dir)
