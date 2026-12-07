# Bimodal Cervical Screening Prototype: Quantitative Cytology and Electronic Nose

Modular screening prototype developed in Python for non-invasive cervical lesion assessment. The repository implements two independent analytical pipelines integrated into a single user interface (`app.py`):

1. **Cytology Computer Vision Module (`src/cytology/`):** Unsupervised hierarchical segmentation in CIELAB space, biophysical feature extraction, Mutual Information selection, and leak-free classification using the SIPaKMeD dataset (\(N = 4,049\) isolated cells across 966 whole-slide images).
2. **Electronic Nose Module (`src/enose/`):** Reserved for the development and integration of the electronic nose analysis pipeline.

Both modules operate as standalone decision-support tools without cross-modal diagnostic fusion.

## 1. Repository Structure

```text
bimodal-screening-prototype/
├── data/
│   └── raw/
│       └── sipakmed/                  # SIPaKMeD cropped cell images (.bmp) and ground truth (.dat)
├── models/
│   └── cytology_classifier.joblib     # Serialized scaler, Top-22 MI selector, and Gradient Boosting model
├── results/
│   ├── cytology_confusion_matrix.png  # Confusion matrix and Top-15 Mutual Information ranking
│   ├── cytology_feature_selection.csv # Mutual Information scores across all 34 biophysical features
│   ├── cytology_features.csv          # Tabular dataset of 34 extracted descriptors (4,049 cells)
│   ├── cytology_model_comparison.csv  # Grouped cross-validation and test metrics across 4 classifiers
│   ├── cytology_roc_pr_youden.png     # Binary ROC/PR curves and Youden-indexed operating thresholds
│   ├── feature_distributions.png     # Boxplots of key morphometric, CIELAB, and GLCM descriptors
│   ├── segmentation_examples.png     # Visual comparison of CIELAB + Otsu masks against ground truth
│   ├── segmentation_metrics.csv      # Per-cell Dice (DSC) and IoU scores (4,049 rows)
│   └── segmentation_summary.csv      # Mean and standard deviation of Dice/IoU by class
├── src/
│   ├── cytology/
│   │   ├── __init__.py
│   │   ├── segmentation.py            # Hierarchical CIELAB + Otsu segmentation and Dice/IoU validation
│   │   ├── features.py                # Extraction of 34 morphometric, CIELAB, and GLCM descriptors
│   │   └── train_models.py            # StratifiedGroupKFold training, MI selection, and Youden analysis
│   └── enose/
│       └── ...                        # Reserved for Electronic Nose module files
├── app.py                             # Streamlit prototype interface
├── requirements.txt                   # Python dependencies
└── README.md
```

### Main Files

- **`src/cytology/segmentation.py`:** Converts RGB microscopy images to perceptual CIELAB space, isolates the whole cell using chromatic salience and global Otsu thresholding, and segments the nucleus using local Otsu thresholding. Validates the resulting masks against expert `.dat` polygons using the Dice Similarity Coefficient (DSC) and Intersection over Union (IoU).
- **`src/cytology/features.py`:** Computes 34 quantitative descriptors per cell from the binary nuclear and cytoplasmic masks. Exports `results/cytology_features.csv` and `results/feature_distributions.png`.
- **`src/cytology/train_models.py`:** Splits the dataset by source slide ID using `StratifiedGroupKFold` (\(k = 5\)) to prevent data leakage. Selects the Top 22 features via Mutual Information, benchmarks four classifiers, calibrates binary thresholds using Youden's \(J\) index, and exports `models/cytology_classifier.joblib`.
- **`src/enose/`:** Reserved for Electronic Nose module files and their descriptions.
- **`app.py`:** Interactive Streamlit application hosting both independent modules in separate views for single-cell image analysis and volatile profile evaluation.

## 2. Cytology Methodology and Results

### Segmentation and Biophysical Descriptors

The cytology module processes 4,049 cropped single-cell images across five SIPaKMeD classes. Each segmented cell is represented by 34 features:

| Feature group | Count | Extracted variables |
|---|---:|---|
| Morphometry | 15 | Nuclear and whole-cell area, perimeter, circularity, eccentricity, solidity, aspect ratio, cytoplasmic area, \(N/C\) ratio, and nuclear area fraction |
| CIELAB Colorimetry | 13 | Mean and standard deviation of \(L^\*, a^\*, b^\*\) in the nucleus and cytoplasm, plus hyperchromasia contrast \(\Delta L^\* = \bar{L}^\*_{\text{cyto}} - \bar{L}^\*_{\text{nuc}}\) |
| Chromatin Texture (GLCM) | 6 | Contrast, dissimilarity, homogeneity, energy, ASM, and correlation on 32-level quantized nuclear \(L^\*\), averaged across four orientations |

Unsupervised segmentation validation across all 4,049 cells (`results/segmentation_summary.csv`):

| Class | Cells (N) | Nucleus Dice (μ ± σ) | Nucleus IoU (μ ± σ) | Cell Dice (μ ± σ) | Cell IoU (μ ± σ) |
|---|---:|---:|---:|---:|---:|
| Dyskeratotic | 813 | \(0.8239 \pm 0.1495\) | \(0.7222 \pm 0.1748\) | \(0.7559 \pm 0.0994\) | \(0.6179 \pm 0.1305\) |
| Koilocytotic | 825 | \(0.7321 \pm 0.2307\) | \(0.6194 \pm 0.2355\) | \(0.7482 \pm 0.1315\) | \(0.6137 \pm 0.1550\) |
| Metaplastic | 793 | \(0.7110 \pm 0.2324\) | \(0.5944 \pm 0.2427\) | \(0.8307 \pm 0.0931\) | \(0.7206 \pm 0.1292\) |
| Parabasal | 787 | \(0.6939 \pm 0.2241\) | \(0.5729 \pm 0.2467\) | \(0.6632 \pm 0.1440\) | \(0.5122 \pm 0.1512\) |
| Superficial-Intermediate | 831 | \(0.6517 \pm 0.3373\) | \(0.5669 \pm 0.3379\) | \(0.7694 \pm 0.2324\) | \(0.6698 \pm 0.2403\) |
| **Global** | **4,049** | **\(0.7225 \pm 0.2495\)** | **\(0.6153 \pm 0.2596\)** | **\(0.7537 \pm 0.1584\)** | **\(0.6273 \pm 0.1804\)** |

### Leak-Free Classification Performance

Cells are grouped by source slide ID (001 to 966) before splitting into 3,239 training cells (773 source images) and 810 test cells (193 source images).

The classification pipeline uses `RobustScaler` and the Top 22 Mutual Information descriptors. Results are stored in `results/cytology_model_comparison.csv`.

| Classifier (Top 22 MI) | Grouped CV F1-Macro (μ ± σ) | Test Accuracy | Test F1-Macro | Test ROC-AUC (OvR) |
|---|---:|---:|---:|---:|
| Gradient Boosting | \(0.9142 \pm 0.0151\) | 0.9173 | 0.9184 | 0.9895 |
| SVM (RBF) | \(0.9104 \pm 0.0154\) | 0.9173 | 0.9176 | 0.9826 |
| Random Forest | \(0.9113 \pm 0.0155\) | 0.9136 | 0.9146 | 0.9900 |
| Logistic Regression | \(0.8609 \pm 0.0306\) | 0.8457 | 0.8457 | 0.9750 |

**Binary screening evaluation:** Normal vs. Abnormal/Atypical at Youden's \(J\) optimal operating point.

- **SVM (RBF):** ROC-AUC = 0.9823, PR-AUC = 0.9790, \(J = 0.8873\) at threshold 0.3194, with sensitivity = 93.29% and specificity = 95.44%.
- **Random Forest:** ROC-AUC = 0.9857, PR-AUC = 0.9810, \(J = 0.8791\) at threshold 0.3309, with sensitivity = 97.87% and specificity = 90.04%.

## 3. Electronic Nose Methodology and Results

Reserved for the Electronic Nose methodology, sensor setup, and validation metrics.

## 4. Installation and Execution

### Step 1. Clone the repository and create a virtual environment

```powershell
git clone https://github.com/ariadnaguzman-commits/bimodal-screening-prototype.git
cd bimodal-screening-prototype
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 2. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Core libraries include NumPy, Pandas, SciPy, Scikit-learn, scikit-image, OpenCV, Matplotlib, Joblib, and Streamlit.

### Step 3. Run the cytology pipeline

To reproduce segmentation metrics, feature extraction, and model training from the repository root:

```powershell
python src/cytology/segmentation.py
python src/cytology/features.py
python src/cytology/train_models.py
```

### Step 4. Launch the prototype interface

```powershell
streamlit run app.py
```

## 5. User Interface

The Streamlit application (`app.py`) organizes both screening modalities into independent tabs.

### Cytology Analysis

Upload a cropped single-cell microscopy image (`.bmp`, `.png`, or `.jpg`).

The application runs `segment_cell()`, extracts the 34 biophysical descriptors via `extract_cell_features()`, and applies the model stored in `models/cytology_classifier.joblib`.

The interface displays:

- The original image alongside the segmented nuclear and cytoplasmic contour overlay.
- Extracted biophysical biomarkers, including the \(N/C\) ratio, nuclear area, hyperchromasia contrast \(\Delta L^\*\), and GLCM chromatin texture.
- The predicted cellular category across the five SIPaKMeD classes.
- The class probability distribution and binary screening indicator calibrated with Youden's \(J\) threshold.

### Electronic Nose Analysis

Reserved for the Electronic Nose interface workflow and outputs.

### Interface Screenshots

Reserved for final Streamlit interface screenshots.