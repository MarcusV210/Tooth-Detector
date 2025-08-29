# 🦷 DentalVis - Tooth Detection & Numbering with YOLOv8  

This project uses YOLOv8s and YOLOv8n to detect and assign FDI numbers to teeth. 


## Environment Setup  

### 1. Clone the repository:  
```bash
git clone https://github.com/MarcusV210/Tooth-Detector.git
cd DentalVis-Project
```

---

### 2. Install dependencies:
```bash
pip install -r requirements.txt
```

---

### 3. Run files in order

#### a. Split the dataset (If not already split. If you have cloned the repo, then no need to split.)
```bash
python split.py
```

#### b. Train the model
This file will take a long time to run if using YOLOv8s but relatively less time for YOLOv8n. This files also validates the model.
```bash
python train.py
```

#### c. Test the model
This file will test the model on unseen test data (Split earlier).
```bash
python test.py
```

#### d. Predict boxes on a sample image(s).
This file will predict the boxes labelled with teeth FDI numbers. It takes as input just a single image or a folder containing multiple images. The output is a tensor of box corners, confidence score and class index. 
```bash
python predict.py 
```
The image is saved in the directory runs/predict.

The file also contains post processing functions which is immediately operated upon the resulant boxes and printed to the console. 

---

## 4. File structure
```
DENTALVIS-PROJECT/
│── runs/
│ └── detect/
│ ├── predict_1sample/
│ ├── predict2_full_folder/
│ ├── tooth_detector_nano/
│ ├── tooth_detector_small/
│ ├── val_nano/
│ └── val_small/
│
│── ToothNumber_TaskDataset/
│ ├── images/
│ │ ├── 3_sample_images/
│ │ ├── predict/
│ │ ├── test/
│ │ ├── train/
│ │ └── val/
│ │
│ ├── labels/
│ │ ├── test/
│ │ ├── train/
│ │ └── val/
│ │
│ ├── test.cache
│ ├── train.cache
│ ├── val.cache
│ └── data.yaml
│
│── _label_validation_report.csv
│── graphs.py
│── LossCurves.png
│── postprocessing.py
│── predict.py
│── README.md
│── requirements.txt
│── split.py
│── test.py
│── train.py
│── yolov8n.pt
│── yolov8s.pt
```
 
 ---

 ## 5. Outputs 
 The oututs are the annotated images, result metrics, and post-processing steps as well. 