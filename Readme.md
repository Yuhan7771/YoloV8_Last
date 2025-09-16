# Crack Segmentation — Environment Setup (Conda)

---

## 0) Prerequisites
- Install **Miniforge/Conda** (recommended) and ensure `conda` is on your PATH.
- Windows users: prefer a path without spaces, e.g. `C:\miniforge3`.

---

## 1) Create & activate the environment
Choose a name you like (here we use `crackseg`). Python 3.10 is a safe baseline for current PyTorch & libs.

```bash
conda create -n crackseg python=3.10 -y
conda activate crackseg
```

---

## 2) Install PyTorch (pick ONE)
> See https://pytorch.org/get-started/locally/ if you need a different CUDA version.

### A) **GPU (CUDA 12.1)** — NVIDIA
```bash
conda install -n crackseg pytorch torchvision pytorch-cuda=12.1 -c pytorch -c nvidia -y
```

### B) **CPU‑only**
```bash
conda install -n crackseg pytorch torchvision cpuonly -c pytorch -y
```

---

## 3) Install the rest of Python packages
The file below **excludes PyTorch** to keep things portable across CPU/GPU setups.

```bash
pip install -r requirements.txt
```
---


# Training & Evaluation Guide

## 1) Dataset directory layout

### Folder structure (required)
```
project_root/
├── dataset/
│   └── cracks/
│       ├── train/
│       │   ├── images/
│       │   └── masks/    
│       └── test/
│           ├── images/
│           └── masks/   
├── dataset.yaml          
└── other_project_files/
```

```bash 
# Run the follow commands for conversion, you should just see a labels folder within train and test
python Convert_2_Yolo.py # Converts the masks to yolo labels 

python Validation_convert.py # Check if the labeling matches the original mask
```
## 2) Training the YoloV8 (running it in commandline)

```bash
yolo task=segment mode=train model=yolov8n-seg.pt \
data=dataset.yaml \
epochs=20 \
imgsz=448 \
batch=8 \
project=./train_runs \
name=yolov8_v1 \
device=0  # 0 for first GPU, 'cpu' for CPU only
```
```bash
# Or one line copy and paste 

yolo task=segment mode=train model=yolov8n-seg.pt data=dataset.yaml epochs=20 imgsz=448 batch=8 project=./train_runs name=yolov8_v1 device=0

```

```

Common flags and defaults:

task=segment — segmentation task (detect for object detection, classify for classification)
mode=train — start training
model=yolov8n-seg.pt — pretrained model (YOLOv8n for segmentation)
data — path to your dataset YAML file
epochs — number of epochs (default: 100 if not specified)
imgsz — image size (default: 640)
batch — batch size (default: 16)
project — folder to save runs # Results are training are found here
name — subfolder for this run
device — GPU id (0) or 'cpu'

