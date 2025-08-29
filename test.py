from ultralytics import YOLO # type: ignore

# Load model
model = YOLO("runs/detect/tooth_detector_3/weights/best.pt")

# Run on test data
metrics = model.val(data="ToothNumber_TaskDataset/data.yaml", split="test")
print(metrics)