import os
from ultralytics import YOLO

def main():
    # Automatically gets the exact path to 'streetlight_dataset' next to this script
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, "streetlight_dataset")

    # Load a pre-trained YOLO11 nano classification model (auto-downloads on first run)
    model = YOLO("yolo11n-cls.pt")

    # Train the model on your dataset
    results = model.train(
        data=dataset_path,
        epochs=50,
        imgsz=224,
        batch=16,
        project=os.path.join(base_dir, "runs"),  # Saves outputs inside your streetlight folder
        name="streetlight_model"
    )

    print("Training complete! Your best model is saved at:")
    print(os.path.join(base_dir, "runs", "streetlight_model", "weights", "best.pt"))

if __name__ == "__main__":
    main()
