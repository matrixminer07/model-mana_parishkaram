
from ultralytics import YOLO

model = YOLO(
    "runs/detect/runs/garbage/garbage_clean_v1/weights/best.pt"
)

metrics = model.val(
    data="data.yaml",
    split="test",
    imgsz=640,
    conf=0.15,
    iou=0.45,
    plots=True,
    project="runs/final_evaluation",
    name="garbage_conf_015"
)

print("\nFINAL TEST PERFORMANCE")
print("-----------------------")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
