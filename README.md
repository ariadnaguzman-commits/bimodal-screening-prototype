
# Bimodal Cervical Screening Prototype: Quantitative Cytology and Electronic Nose

Modular screening prototype developed in Python for non-invasive cervical lesion assessment. The repository implements the quantitative cytology computer vision pipeline and defines the modular architecture for the electronic nose and clinical interface components.

1. **Cytology Computer Vision Module (`src/cytology/`) (Completed):** Unsupervised hierarchical segmentation in CIELAB space, biophysical feature extraction, Mutual Information feature selection, and leak-free classification on the SIPaKMeD dataset ($N = 4,049$ isolated cells across 966 whole-slide images).
2. **Electronic Nose Module (`src/enose/`) (Future Work):** Architectural placeholders for volatile organic compound (VOC) sensor preprocessing, feature extraction, and classification pending hardware acquisition.
3. **User Interface (`app.py`) (Future Work):** Planned clinical triage interface for single-cell cytology inference and multimodal risk integration.

### Academic Context & Team

- **Institution:** Universidad Nacional Autónoma de México (UNAM), Facultad de Ciencias, Licenciatura en Física Biomédica
- **Course:** Instrumentación Biomédica (Grupo 3020, Semestre 2027-1)
- **Authors:** Arturo Arroyo, Paola Canela, Ariadna Paola Guzmán Morales
- **Date:** December 2026

---
## 1. Repository Structure

```text
bimodal-screening-prototype/
├── data/
│   └── raw/
│       └── sipakmed/                          # SIPaKMeD or custom single-cell images (.bmp) and optional .dat contours
├── models/
│   └── cytology_classifier.joblib             # Serialized imputer, Top-22 MI selector, and Gradient Boosting model
├── results/
│   ├── cytology_all_confusion_matrices.png    # Appendix 1x3 confusion matrices (SVM, RF, LR)
│   ├── cytology_all_roc_pr.png                # Appendix 1x3 binary ROC/PR curves (GB, SVM, RF, LR)
│   ├── cytology_confusion_matrix.png          # Gradient Boosting confusion matrix and Top-15 MI ranking
│   ├── cytology_feature_selection.csv         # Mutual Information scores across all 34 biophysical features
│   ├── cytology_features.csv                  # Tabular dataset of 34 extracted descriptors (4,049 cells)
│   ├── cytology_model_comparison.csv          # Grouped cross-validation and test metrics across 4 classifiers
│   ├── cytology_roc_pr_youden.png             # Binary ROC/PR curves and Youden-indexed operating thresholds
│   ├── feature_distributions.png              # Boxplots of key morphometric, CIELAB, and GLCM descriptors
│   ├── segmentation_examples.png              # Visual comparison of CIELAB + Otsu masks against ground truth
│   ├── segmentation_metrics.csv               # Per-cell Dice (DSC) and IoU scores (4,049 rows)
│   ├── segmentation_summary.csv               # Mean and standard deviation of Dice/IoU by class
│   └── Notebooks/
│       ├── Notebook_Modelo.ipynb              # Interactive single-cell cytology inference and visualization
│       └── Notebook_nariz_en_vivo.ipynb        # Real-time electronic nose data acquisition and live testing
├── src/
│   ├── cytology/
│   │   ├── __init__.py
│   │   ├── segmentation.py                    # Hierarchical CIELAB + Otsu segmentation and Dice/IoU validation
│   │   ├── features.py                        # Extraction of 34 morphometric, CIELAB, and GLCM descriptors
│   │   └── train_models.py                    # StratifiedGroupKFold training, MI selection, and Youden analysis
│   └── enose/
│       ├── __init__.py
│       ├── preprocessing.py                   # [Future Work] MOX sensor baseline and drift preprocessing
│       ├── features.py                        # [Future Work] VOC transient and steady-state feature extraction
│       ├── train_models.py                    # [Future Work] VOC classification and bimodal fusion
│       ├── adquisición_nariz_electronica_v2.ino # ESP32 firmware for MOX gas sensor array acquisition
│       └── Calibración_Sensores_Enose.ipynb   # MOX gas sensor calibration analysis and response curves
├── app.py                                     # [Future Work] Clinical screening interface placeholder
├── requirements.txt                           # Python dependencies
└── README.md

## 2. Quickstart & Step-by-Step Execution

### Step 1. Clone & Install Dependencies

Create a virtual environment and install the required scientific Python stack (NumPy, Pandas, SciPy, scikit-learn, scikit-image, OpenCV, Matplotlib, and Joblib).

```powershell
git clone https://github.com/ariadnaguzman-commits/bimodal-screening-prototype.git
cd bimodal-screening-prototype
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 2. Prepare Input Data (SIPaKMeD or Custom Cytology Datasets)

Precomputed outputs and the trained model are already stored in `results/` and `models/`. To reproduce the pipeline or evaluate new Pap-stained single-cell images, place your class folders inside `data/raw/sipakmed/` following this directory convention:

```text
data/raw/sipakmed/
└── im_<ClassName>/
    └── CROPPED/
        ├── 001_01.bmp          # Required: isolated single-cell image (brightfield Pap stain)
        ├── 001_01_nuc.dat      # Optional: comma-separated (x, y) nuclear boundary coordinates
        └── 001_01_cyt.dat      # Optional: comma-separated (x, y) cytoplasmic boundary coordinates
```

**Ground-truth polygons (`.dat`):** Only required if running `segmentation.py` to benchmark Dice and IoU against manual annotations.

**Custom image batches:** `features.py` and inference with `models/cytology_classifier.joblib` work directly on standalone `.bmp` single-cell crops without `.dat` files, inferring the class label from the parent `im_<ClassName>` folder name.

### Step 3. Execute the Cytology Pipeline

Run the three modules sequentially from the repository root.

**Unsupervised Cell & Nucleus Segmentation**

```powershell
python src/cytology/segmentation.py
```

**Process:** Converts BGR images to CIELAB, isolates whole-cell and nuclear masks via scaled and local Otsu thresholding, and compares predicted masks against expert `.dat` contours.

**Outputs:**
- `results/segmentation_metrics.csv`
- `results/segmentation_summary.csv`
- `results/segmentation_examples.png`

**Biophysical Feature Extraction**

```powershell
python src/cytology/features.py
```

**Process:** Computes 34 morphometric, CIELAB colorimetric, and GLCM chromatin texture features per segmented cell.

**Outputs:**
- `results/cytology_features.csv`
- `results/feature_distributions.png`

**Leak-Free Training & Youden Threshold Calibration**

```powershell
python src/cytology/train_models.py
```

**Process:** Splits cells by source slide using `StratifiedGroupKFold` ($k = 5$), selects Top-22 features via Mutual Information, benchmarks four classifiers, and calibrates binary screening thresholds using Youden's $J$.

**Outputs:**
- `models/cytology_classifier.joblib`
- `results/cytology_feature_selection.csv`
- `results/cytology_model_comparison.csv`
- `results/cytology_confusion_matrix.png`
- `results/cytology_roc_pr_youden.png`

### Step 4. Single-Image Inference with the Trained Model

To classify a new cropped single-cell image directly using the serialized artifact:

```python
import cv2
import joblib
from src.cytology.features import extract_cell_features
import pandas as pd

artifact = joblib.load("models/cytology_classifier.joblib")
img_bgr = cv2.imread("path/to/cell_crop.bmp")
feats = extract_cell_features(img_bgr)

X_new = pd.DataFrame([feats])[artifact["feature_names"]]
pred_idx = artifact["pipeline"].predict(X_new)[0]
pred_class = artifact["class_names"][pred_idx]
print(f"Predicted cellular category: {pred_class}")
```

## 3. Cytology Methodology & Benchmark Results

### 3.1. Biophysical Descriptors (34 Features)

| Feature group | Count | Extracted variables |
|---|---:|---|
| Morphometry | 15 | Nuclear and whole-cell area, perimeter, circularity, eccentricity, solidity, aspect ratio, cytoplasmic area, $N/C$ ratio, and nuclear area fraction |
| CIELAB Colorimetry | 13 | Mean and standard deviation of L*, a*, b* in the nucleus and cytoplasm, plus hyperchromasia contrast ΔL* = mean cytoplasmic L* - mean nuclear L* |
| Chromatin Texture (GLCM) | 6 | Contrast, dissimilarity, homogeneity, energy, ASM, and correlation on 32-level quantized nuclear $L^*$, averaged across four orientations ($0^\circ, 45^\circ, 90^\circ, 135^\circ$) |

### 3.2. Unsupervised Segmentation Validation ($N = 4,049$)

| Class | Cells (N) | Nucleus Dice ($\mu \pm \sigma$) | Nucleus IoU ($\mu \pm \sigma$) | Cell Dice ($\mu \pm \sigma$) | Cell IoU ($\mu \pm \sigma$) |
|---|---:|---:|---:|---:|---:|
| Dyskeratotic | 813 | $0.8239 \pm 0.1495$ | $0.7222 \pm 0.1748$ | $0.7559 \pm 0.0994$ | $0.6179 \pm 0.1305$ |
| Koilocytotic | 825 | $0.7321 \pm 0.2307$ | $0.6194 \pm 0.2355$ | $0.7482 \pm 0.1315$ | $0.6137 \pm 0.1550$ |
| Metaplastic | 793 | $0.7110 \pm 0.2324$ | $0.5944 \pm 0.2427$ | $0.8307 \pm 0.0931$ | $0.7206 \pm 0.1292$ |
| Parabasal | 787 | $0.6939 \pm 0.2241$ | $0.5729 \pm 0.2467$ | $0.6632 \pm 0.1440$ | $0.5122 \pm 0.1512$ |
| Superficial-Intermediate | 831 | $0.6517 \pm 0.3373$ | $0.5669 \pm 0.3379$ | $0.7694 \pm 0.2324$ | $0.6698 \pm 0.2403$ |
| **Global** | **4,049** | **$0.7225 \pm 0.2495$** | **$0.6153 \pm 0.2596$** | **$0.7537 \pm 0.1584$** | **$0.6273 \pm 0.1804$** |

### 3.3. Leak-Free Classification Performance

Cells are grouped by source slide ID (001 to 966) before splitting into 3,239 training cells (773 source images) and 810 test cells (193 source images).

Each pipeline applies median imputation (`SimpleImputer`), feature scaling (`StandardScaler` for SVM and Logistic Regression), and Top-22 Mutual Information selection (`SelectKBest`).

| Classifier (Top 22 MI) | Grouped CV F1-Macro ($\mu \pm \sigma$) | Test Accuracy | Test F1-Macro | Test ROC-AUC (OvR) |
|---|---:|---:|---:|---:|
| Gradient Boosting | $0.9142 \pm 0.0151$ | 0.9173 | 0.9184 | 0.9895 |
| SVM (RBF) | $0.9104 \pm 0.0154$ | 0.9173 | 0.9176 | 0.9826 |
| Random Forest | $0.9113 \pm 0.0155$ | 0.9136 | 0.9146 | 0.9900 |
| Logistic Regression | $0.8609 \pm 0.0306$ | 0.8457 | 0.8457 | 0.9750 |

**Binary screening evaluation:** Normal/Benign (Metaplastic, Parabasal, Superficial-Intermediate) vs. Abnormal/Atypical (Koilocytotic, Dyskeratotic), evaluated at Youden's $J$ optimal operating point.

- **SVM (RBF):** ROC-AUC = 0.9823, PR-AUC = 0.9790, $J = 0.8873$ at threshold 0.3194 (Sensitivity = 93.29%, Specificity = 95.44%).
- **Random Forest:** ROC-AUC = 0.9857, PR-AUC = 0.9810, $J = 0.8791$ at threshold 0.3309 (Sensitivity = 97.87%, Specificity = 90.04%).

## 4. Future Work

**Electronic Nose Pipeline (`src/enose/`):** Implement MOX sensor baseline correction, drift compensation, transient and steady-state VOC feature extraction, and supervised classification once gas sensor array measurements are collected.

**Clinical Prototype Interface (`app.py`):** Implement a lightweight web application loading `models/cytology_classifier.joblib` to display cell segmentation overlays, key biophysical biomarkers ($N/C$ ratio, nuclear area, $\Delta L^*$, GLCM contrast), and Youden-calibrated screening alerts alongside VOC results.
