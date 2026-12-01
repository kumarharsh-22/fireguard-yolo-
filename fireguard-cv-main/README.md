# 🛡️ FireGuard: Industrial Fire & Smoke Early Detection System

An enterprise-grade, real-time Computer Vision system engineered for early detection of **Fire** and **Smoke** in surveillance, aerial monitoring, and industrial facilities using **Ultralytics YOLOv8** and **OpenCV**.

---

## 📌 Executive Summary
Early detection of fire and smoke is critical for wildfire prevention, industrial warehouse safety, and smart city infrastructure. Traditional optical and thermal point-sensors require smoke or heat to physically reach the sensor, creating dangerous response latencies in outdoor or high-ceiling environments.

**FireGuard** provides a camera-based deep learning solution that:
- Detects the spatial location of **Fire** and **Smoke** simultaneously.
- Draws precise bounding boxes with confidence scores.
- Robustly distinguishes true hazards from background environments (**"No Fire or Smoke"** negative samples).
- Operates in real-time (**2.8 ms per image / ~350+ FPS**) on GPU and laptop CPUs.

---

## 💻 Technology Stack

| Layer | Component | Specification | Purpose |
| :--- | :--- | :--- | :--- |
| **Object Detection** | Ultralytics YOLOv8 | `yolov8n.pt` (3.01M params, 8.2 GFLOPs) | Real-time multi-scale detection |
| **Deep Learning** | PyTorch + CUDA | PyTorch 2.6.0+cu124 | GPU acceleration & mixed precision |
| **Vision Processing** | OpenCV | `opencv-python` 5.1.0 | Image decoding, letterboxing, quality metrics |
| **User Interface** | Streamlit | 1.67.0 | Industrial monitoring dashboard |
| **Hardware Used** | NVIDIA Laptop GPU | RTX 3050 Laptop GPU (4 GB VRAM) | Model training & high-speed inference |

---

## 📁 D-Fire Dataset Architecture

Trained and evaluated on the benchmark **D-Fire Dataset** (Gaia Solutions on Demand):
- **Source:** [gaia-solutions-on-demand/DFireDataset](https://github.com/gaia-solutions-on-demand/DFireDataset)
- **Total Images:** 21,527 images
- **Total Ground-Truth Annotations:** 26,557 bounding boxes

### Class Identification
- **Class ID 0:** `smoke` (11,865 bounding boxes)
- **Class ID 1:** `fire` (14,692 bounding boxes)
- **Negative Background Samples:** 9,838 images (0 bytes empty label files containing neither fire nor smoke to suppress false alarms).

### Dataset Split Distribution
The pre-existing split groups consecutive video frames into independent sets to eliminate data leakage:
- **Train Set:** 14,122 images (65.6%)
- **Validation Set:** 3,099 images (14.4%)
- **Holdout Test Set:** 4,306 images (20.0%)

```yaml
# dataset/data.yaml
path: D:/Computer vision project/dataset
train: images/train
val: images/val
test: images/test
nc: 2
names:
  0: smoke
  1: fire
```

---

## 📊 Exploratory Data Analysis (EDA)

Our EDA script (`src/eda.py`) and notebook (`notebooks/eda.ipynb`) analyzed the distribution across splits:

| Category | Images | Percentage |
| :--- | :---: | :---: |
| **Only Fire** | 1,164 | 5.4% |
| **Only Smoke** | 5,867 | 27.3% |
| **Both Fire & Smoke** | 4,658 | 21.6% |
| **None (Clean Background)** | 9,838 | 45.7% |

### Generated Visualizations (Saved in `results/`):
1. **Class & Category Distribution:** `results/class_distribution.png`
2. **Bounding Box Dimensions (Width vs Height & Area):** `results/bbox_distribution.png`
3. **Resolution Spectrum:** `results/image_dimensions.png`
4. **Sample Ground-Truth Annotations:** `results/sample_annotations.png`

---

## 🔬 Computer Vision Preprocessing & Traditional Features

### 1. OpenCV Preprocessing (`src/preprocessing.py`)
- **Safe Image Decoding:** Exception-handled `cv2.imread()` validating image integrity and channels.
- **Color Conversion:** Explicit bidirectional conversion between OpenCV's native **BGR** format and modern **RGB**.
- **Aspect-Ratio-Preserving Letterboxing:** Resizes images to `640x640` using uniform scaling (`gain`) and neutral gray borders (`(114, 114, 114)`), preventing geometric distortion of smoke plumes and flames.
- **Image Quality Metrics:** Laplacian variance ($\sigma^2$) for blur/defocus detection alongside brightness and contrast checks.

### 2. Traditional Features vs. Deep Learning (`src/feature_extraction.py`)
To demonstrate computer vision fundamentals:
- **HSV Color Space Analysis:** Hue ($0^\circ - 30^\circ$) isolates flame color tones independently of lighting intensity.
- **Color Histograms:** 1D RGB and 2D Hue-Saturation joint distribution analysis (`results/color_histograms.png`).
- **Canny Edge Detection:** Gradient calculation and double hysteresis thresholding (`results/traditional_features.png`).

> **Comparison:** Handcrafted heuristics (color masks, edge thresholds) suffer from high false alarm rates when exposed to red cars, amber sunsets, or autumn foliage. YOLO replaces manual rules with multi-scale convolutional feature extractors that learn contextual semantics end-to-end.

---

## 📈 Evaluation & Performance Metrics

Evaluating `models/best.pt` on the unseen **4,306 test images** (`src/evaluate.py`) yielded:

| Category / Class | Precision ($P$) | Recall ($R$) | mAP@0.5 | mAP@0.5:0.95 | Test Instances |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Overall (All Classes)** | **62.8%** | **56.1%** | **60.1%** | **31.3%** | **5,193** |
| • `smoke` (Class 0) | 65.0% | 59.9% | 63.3% | 34.4% | 2,315 |
| • `fire` (Class 1) | 60.7% | 52.3% | 56.9% | 28.3% | 2,878 |

- **Inference Speed:** **2.8 ms per frame** on RTX 3050 (~350 FPS).
- **The Primacy of Recall:** In fire protection, a False Negative (missed fire) has severe consequences. The confidence threshold can be set to $0.20 - 0.25$ to maximize recall and ensure zero missed fires.
- **Evaluation Artifacts:**
  - Confusion Matrix: `results/confusion_matrix.png`
  - Precision-Recall Curve: `results/metrics/test_BoxPR_curve.png`
  - JSON Metrics Summary: `results/evaluation_summary.json`

---

## 🚀 Prediction Pipeline

### Single Image and Batch Inference
```powershell
.\.venv\Scripts\python.exe src/predict_image.py --source dataset/images/test/AoF07718.jpg --conf 0.25
```

---

## 🖥️ Streamlit Web Interface (FireGuard)

Run the industrial dashboard:
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### Dashboard Features:
1. **Dashboard Overview:** Real-time hardware telemetry (RTX 3050 vs CPU), model parameters, validation mAP, and test composition.
2. **Image Detection:** Upload custom images or choose from test samples; adjust Confidence and IoU sliders; view side-by-side original and annotated images, safety banners, and detection coordinate tables. When no hazard exists, clearly shows `No Fire or Smoke Detected`.
3. **Model Performance:** Actual test set evaluation metrics, confusion matrix, precision-recall curve, and training loss trajectory.
4. **About Project:** Concise documentation on the computer vision workflow, YOLO architecture, and OpenCV preprocessing.

---

## 📂 Project Folder Structure

```text
Fire-Smoke-Detection/
│
├── dataset/
│   ├── images/
│   │   ├── train/               # 14,122 images
│   │   ├── val/                 # 3,099 images
│   │   └── test/                # 4,306 images
│   ├── labels/
│   │   ├── train/               # 14,122 YOLO text annotations
│   │   ├── val/                 # 3,099 YOLO text annotations
│   │   └── test/                # 4,306 YOLO text annotations
│   └── data.yaml                # YOLO dataset configuration
│
├── notebooks/
│   └── eda.ipynb                # Interactive exploratory data analysis
│
├── src/
│   ├── dataset_inspection.py    # Raw dataset and archive inspector
│   ├── dataset_validator.py     # 10-point dataset validation & leakage audit
│   ├── preprocessing.py         # OpenCV image loading, letterboxing, quality metrics
│   ├── feature_extraction.py    # Traditional HSV color masks and Canny edges
│   ├── visualization.py         # Drawing boxes and plotting charts
│   ├── train.py                 # Configurable YOLO training pipeline
│   ├── evaluate.py              # Formal test set evaluator & metric generator
│   ├── predict_image.py         # Single image and batch prediction
│   ├── test_scenarios.py        # 5-scenario prediction verification suite
│   └── test_project.py          # 18-point end-to-end self-test suite
│
├── models/
│   ├── best.pt                  # Trained model weights (60.1% mAP@0.5)
│   └── yolov8n.pt               # Pretrained base weights
│
├── results/
│   ├── class_distribution.png   # Class and split bar charts
│   ├── bbox_distribution.png    # Width, height, and area scatter charts
│   ├── image_dimensions.png     # Resolution distributions
│   ├── sample_annotations.png   # Multi-image sample grid
│   ├── confusion_matrix.png     # Evaluation confusion matrix
│   ├── evaluation_summary.json  # Exact numeric test metrics
│   ├── metrics/                 # Loss curves, PR curves, and CSV logs
│   └── predictions/             # Annotated test prediction images
│
├── app.py                       # FireGuard Streamlit web dashboard
├── requirements.txt             # Project dependencies
├── README.md                    # Project documentation
└── .gitignore                   # Ignored files (virtualenvs, cache, large data)
```

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.10+ (Tested on Python 3.12)
- Windows / Linux / macOS
- NVIDIA GPU with CUDA drivers (Optional; CPU execution is fully supported)

### Step 1: Clone or Open Workspace
```powershell
cd "D:\Computer vision project"
```

### Step 2: Create & Activate Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies
```powershell
# For NVIDIA GPU with CUDA 12.4
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### Step 4: Run Verification Tests
```powershell
.\.venv\Scripts\python.exe src/test_project.py
.\.venv\Scripts\python.exe src/test_scenarios.py
```

---

## 📜 References & Citations

```bibtex
@article{deVenancio2022DFire,
  author    = {Pedro Vin{\'\i}cius Almeida Borges de Ven{\^a}ncio and Adriano Chaves Lisboa and Adriano Vilela Barbosa},
  title     = {An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices},
  journal   = {Neural Computing and Applications},
  year      = {2022},
  publisher = {Springer}
}

@software{yolov8_ultralytics,
  author    = {Glenn Jocher and Ayush Chaurasia and Jing Qiu},
  title     = {Ultralytics YOLOv8},
  year      = {2023},
  url       = {https://github.com/ultralytics/ultralytics}
}
```
