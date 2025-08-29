from ultralytics import YOLO # type: ignore
from postprocessing import separate_arches, divide_quadrants, detect_missing_teeth, to_detections, sort_teeth, assign_fdi_numbers 

# Load model
model = YOLO("runs/detect/tooth_detector_4/weights/best.pt")

# Prediction
results = model.predict(source="ToothNumber_TaskDataset/images/predict", save=True, conf=0.25)

# Post processing
detections = to_detections(results) #Converted to detections

upper, lower = separate_arches(detections)
labelled_teeth = assign_fdi_numbers(upper, lower)
missing_teeth = detect_missing_teeth(labelled_teeth)

# Post processing results

print("Line 19")
print("Upper teeth : ")
for u in upper:
    print(u, sep='\n')

print("\n\nLower teeth : ")
for l in lower:
    print(l, sep='\n')

print("\n\nFDI labels : ", labelled_teeth.keys())
print("\n\nMissing teeth : ", missing_teeth)