from ultralytics import YOLO # type: ignore

# Model load
model = YOLO("yolov8s.pt") # models used : [yolov8n.pt, yolov8s.pt]

# Model train
model.train(
    data="ToothNumber_TaskDataset/data.yaml",
    epochs=25,
    patience=20,
    batch=4,
    workers=0,
    imgsz=640,
    lr0=2e-4,
    optimizer="AdamW",
    cos_lr=True,
    hsv_h=0.0, hsv_s=0.1, hsv_v=0.1,
    mosaic=0.5, mixup=0.0,
    rect=True,
    name="tooth_detector_4"
)

# Evaluate
metrics = model.val()
print(metrics)