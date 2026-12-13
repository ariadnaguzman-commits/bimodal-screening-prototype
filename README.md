# Bimodal Cervical Screening Prototype

**Volatile amine sensing and quantitative cervical cytology**

Course project for *Instrumentación Biomédica* (Física Biomédica, Facultad de Ciencias, UNAM, semester 2027-1).

The idea behind the project is to take two parts of a regular gynecological visit that still depend a lot on the person doing them, and measure them instead:

- **Module A: electronic nose.** The Amsel *whiff test* for bacterial vaginosis relies on the examiner smelling volatile amines after adding KOH. We built a small e-nose (ESP32 + MQ-137 + MQ-135 + BME280 in a sealed 1 L chamber) and tested it with ammonium hydroxide phantoms.
- **Module B: quantitative cytology.** Pap smear reading is visual and changes from observer to observer. We wrote an unsupervised CIELAB segmentation pipeline, extracted 34 biophysical descriptors per cell and trained classifiers on SIPaKMeD (4,049 cells), splitting by slide so the test set never shares a slide with training.

The two modules were built and validated separately in the lab. Combining them into a single clinical risk score would need paired patient samples, which is outside the scope of this project.

**Final presentation:** [`docs/presentacion_final.pdf`](docs/presentacion_final.pdf)

---

## Contents

- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Module A: Electronic nose](#module-a-electronic-nose)
- [Module B: Quantitative cytology](#module-b-quantitative-cytology)
- [Limitations and next steps](#limitations-and-next-steps)
- [Team](#team)
- [References](#references)

## Repository layout

```text
bimodal-screening-prototype/
├── docs/
│   ├── presentacion_final.pdf          # final presentation (Dec 2026)
│   └── hardware/                       # e-nose schematic and circuit
├── firmware/
│   └── nariz_electronica_v2/
│       └── nariz_electronica_v2.ino    # ESP32 acquisition firmware (Arduino IDE)
├── notebooks/
│   ├── enose/
│   │   ├── adquisicion_en_vivo.ipynb   # live acquisition panel + per-injection analysis
│   │   └── calibracion_sensores.ipynb  # ΔADC, calibration curves, LOD/LOQ
│   └── cytology/
│       └── prueba_modelo.ipynb         # classify a single cell with the trained model
├── src/
│   ├── enose/
│   │   └── calibration.py              # ΔADC → ppm NH3 and LOD/LOQ status from a CSV
│   └── cytology/
│       ├── segmentation.py             # CIELAB + Otsu segmentation, Dice/IoU validation
│       ├── features.py                 # 34 morphometric, color and GLCM descriptors
│       └── train_models.py             # slide-grouped training, MI selection, Youden
├── models/
│   └── cytology_classifier.joblib      # trained pipeline (imputer + top-22 MI + GB)
├── results/
│   ├── enose/                          # run 1 signals, calibration curves, tables
│   └── cytology/                       # segmentation metrics, features, model results
├── data/raw/                           # raw data goes here (not versioned)
├── app.py                              # placeholder for a future screening interface
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/ariadnaguzman-commits/bimodal-screening-prototype.git
cd bimodal-screening-prototype
python -m venv venv
source venv/bin/activate          # Windows: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`pyserial` and `ipywidgets` are only needed for the live e-nose notebook.

---

## Module A: Electronic nose

### Hardware

<p align="center">
  <img src="docs/hardware/enose_prototype_schematic.png" width="62%" alt="E-nose prototype schematic">
  <img src="docs/hardware/enose_circuit.png" width="36%" alt="E-nose circuit">
</p>

- The **ESP32** sits on the lid of a sealed 1 L glass jar. Inside are the **MQ-137** (ammonia), the **MQ-135** (air quality / NH3) and a **BME280** (temperature, relative humidity and pressure).
- The MQ sensors run at 5 V. Their analog outputs go through 10 kΩ / 10 kΩ dividers into the 12-bit ADC (GPIO34 and GPIO35). The BME280 is on I²C (GPIO21/22).
- The inlet has an air pump and a check valve, the outlet a needle valve, and the sample is injected through a rubber septum.
- **Exposure:** valve closed, pump off. **Purge:** valve open, pump on.

### Measurement cycle

| Baseline | Injection | Exposure | Purge | Rest |
|---|---|---|---|---|
| ≥ 5 min, until the signal is flat (< 5 counts/min) | through the septum, marked in the notebook | 7 min, valve closed | 5–10 min, pump on | 5 min, valve closed |

Each sample takes about 25–30 min.

### Phantoms

We used 1:10 serial dilutions of 28 % NH4OH (F1 = 1.48 M, F2 = 0.148 M, F3 = 0.0148 M) and injected the headspace air above each solution, not the liquid. The nominal concentrations are worked out in appendices C–E of the presentation. They assume 25 °C, 1 atm and a 1000 mL chamber, so they are only good for ordering the samples, not as certified values. NH4OH stands in for the amines released in BV. We had planned a trimethylamine phantom, but it didn't arrive in time.

### How to run it

1. **Firmware.** Open `firmware/nariz_electronica_v2/nariz_electronica_v2.ino` in the Arduino IDE (needs the Adafruit BME280 library) and upload it to the ESP32. Each MQ reading is the average of 20 ADC samples, and the board sends one CSV row every ~1.2 s at 115200 baud:
   `tiempo_s, mq137, mq135, temp_C, humedad_pct, presion_hPa, evento`
2. **Live acquisition.** Close the serial monitor and run `notebooks/enose/adquisicion_en_vivo.ipynb`. Set `PUERTO` in section 1. The panel shows the live plot, tells you when the baseline is flat and saves the injection / `PURGA_ON` / `PURGA_OFF` markers together with the data. There is also a simulation mode (`SIMULAR = True`) if you want to try it without the board.
3. **Calibration.** `notebooks/enose/calibracion_sensores.ipynb` reads the run files from a `Tanda_1/` folder (relative to where Jupyter is started), computes ΔADC for each injection, fits linear and power models and gets LOD/LOQ from the water blank. The raw CSVs aren't in the repo yet. Keep them in `data/raw/enose_csv/` and point the notebook there.
4. **Quick check from the terminal.** `src/enose/calibration.py` has the same ΔADC → ppm → LOD/LOQ logic as section 8 of the live notebook:

   ```bash
   python src/enose/calibration.py data/raw/enose_csv/Tanda_1/tanda1_5_F2_5mL_r1.csv
   ```

### Results (run 1)

<p align="center">
  <img src="results/enose/run1_raw_signals.png" width="80%" alt="Run 1 raw signals">
</p>

We recorded 170 min continuously with seven injections. Both sensors go up right after every NH4OH injection and come back down during the purge. The response grows with concentration and injected volume, and the air and water blanks barely move the signal.

ΔADC = plateau − baseline, taken before `PURGA_ON` ([`results/enose/enose_delta_adc.csv`](results/enose/enose_delta_adc.csv)):

| Sample | ΔADC MQ-137 | ΔADC MQ-135 |
|---|---:|---:|
| Air (1 mL) | −12.7 | −15.3 |
| Water (1 mL) | −1.5 | −2.3 |
| F3 (5 mL) | 7.4 | 18.8 |
| F2 (2 mL) | 4.9 | 23.8 |
| F2 (5 mL) | 49.4 | 93.1 |
| F1 (1 mL) | 69.9 | 125.9 |
| F1 (2 mL) | **117.6** | **206.8** |

<p align="center">
  <img src="results/enose/calibration_mq137.png" width="45%" alt="MQ-137 calibration">
  <img src="results/enose/calibration_mq135.png" width="45%" alt="MQ-135 calibration">
</p>

| Sensor | Selected model | Equation (ΔADC vs ppm) | Inverse | σ blank (ADC) | LOD (ADC) | LOQ (ADC) |
|---|---|---|---|---:|---:|---:|
| MQ-137 | Linear, R² = 0.958 | Δ = 1.29394·ppm + 3.90 | ppm = (Δ − 3.90) / 1.29394 | 3.61 | 11.90 | 36.05 |
| MQ-135 | Power, R² = 0.974 | Δ = 8.2641·ppm^0.7034 | ppm = (Δ / 8.2641)^(1/0.7034) | 1.95 | 6.45 | 19.54 |

LOD = 3.3σ and LOQ = 10σ, with σ taken from the water blank. With these limits the MQ-135 picks up every NH4OH sample (F3 5 mL is *detected*, the rest are *quantifiable*), while the MQ-137 only quantifies F2 5 mL and above.

These curves come from **a single run with no replicates**, so take them as a first approximation. We still need more concentrations and repetitions before calling the sensors calibrated.

---

## Module B: Quantitative cytology

### Pipeline

```
Denoising (median, CIELAB) → Cell mask (saliency + Otsu) → Nucleus mask (optical density + local Otsu)
                           → 34 features → Top-22 MI → classifier + Youden threshold
```

1. **CIELAB transform.** Separates lightness (L\*) from stain color (a\*, b\*).
2. **Whole-cell mask.** Color saliency map, global Otsu threshold scaled to 0.80·T_Otsu, closing and hole filling.
3. **Nucleus mask.** Optical density (255 − L\*) combined with a local Otsu and a P82 threshold (objects ≥ 60 px).
4. **Features (34).**
   - Morphometry (15): areas, perimeters, circularity, eccentricity, solidity, aspect ratio, N/C ratio, nuclear area fraction.
   - CIELAB color (13): mean and SD of L\*, a\*, b\* in nucleus and cytoplasm, plus hyperchromasia contrast ΔL\* = L\*cyto − L\*nuc.
   - GLCM chromatin texture (6): contrast, dissimilarity, homogeneity, energy, ASM and correlation (d = 1, 32 levels, mean of 0°, 45°, 90° and 135°).
5. **Validation without leakage.** `StratifiedGroupKFold` (k = 5) grouped by source slide: 3,239 training cells (773 slides) and 810 test cells (193 slides).

### Data

[SIPaKMeD](https://www.cs.uoi.gr/~marina/sipakmed.html): 4,049 isolated cells from 966 Pap smear images, 5 classes. The dataset is not included. Download it and place it like this:

```text
data/raw/sipakmed/
└── im_<ClassName>/
    └── CROPPED/
        ├── 001_01.bmp          # single-cell crop
        ├── 001_01_nuc.dat      # optional, nucleus contour (only for Dice/IoU)
        └── 001_01_cyt.dat      # optional, cytoplasm contour
```

### How to run it

The trained model and all outputs are already in `models/` and `results/cytology/`, so you only need this if you want to reproduce them.

```bash
python src/cytology/segmentation.py   # masks + Dice/IoU against the .dat contours
python src/cytology/features.py       # 34 descriptors → results/cytology/cytology_features.csv
python src/cytology/train_models.py   # benchmark, Youden thresholds, models/cytology_classifier.joblib
```

To classify a single cell you can use `notebooks/cytology/prueba_modelo.ipynb`, or directly:

```python
import cv2, joblib, pandas as pd
from src.cytology.features import extract_cell_features

artifact = joblib.load("models/cytology_classifier.joblib")
feats = extract_cell_features(cv2.imread("path/to/cell.bmp"))
X = pd.DataFrame([feats])[artifact["feature_names"]]
print(artifact["class_names"][artifact["pipeline"].predict(X)[0]])
```

### Results

**Segmentation** (N = 4,049, against the expert contours):

| Class | N | Nucleus DSC | Cell DSC | Cell IoU |
|---|---:|---:|---:|---:|
| Dyskeratotic | 813 | 0.824 ± 0.150 | 0.756 ± 0.099 | 0.618 |
| Koilocytotic | 825 | 0.732 ± 0.231 | 0.748 ± 0.132 | 0.614 |
| Metaplastic | 793 | 0.711 ± 0.232 | 0.831 ± 0.093 | 0.721 |
| Parabasal | 787 | 0.694 ± 0.224 | 0.663 ± 0.144 | 0.512 |
| Superficial-Intermediate | 831 | 0.652 ± 0.337 | 0.769 ± 0.232 | 0.670 |
| **Global** | **4,049** | **0.723 ± 0.250** | **0.754 ± 0.158** | **0.627** |

<p align="center">
  <img src="results/cytology/segmentation_examples.png" width="45%" alt="Segmentation examples">
</p>

**5-class classification** (810 test cells from unseen slides, top 22 features by mutual information):

| Classifier | Grouped CV F1 (μ ± σ) | Accuracy | F1-macro | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0.914 ± 0.015 | **91.73 %** | **0.918** | 0.990 |
| SVM (RBF) | 0.910 ± 0.015 | 91.73 % | 0.918 | 0.983 |
| Random Forest | 0.911 ± 0.016 | 91.36 % | 0.915 | 0.990 |
| Logistic Regression | 0.861 ± 0.031 | 84.57 % | 0.846 | 0.975 |

<p align="center">
  <img src="results/cytology/cytology_confusion_matrix.png" width="85%" alt="Gradient Boosting confusion matrix and top features">
</p>

**Binary screening** (Normal/Benign = metaplastic, parabasal, superficial-intermediate vs. Atypical = koilocytotic, dyskeratotic), with the threshold chosen by Youden's J:

| Classifier | Threshold | ROC-AUC | PR-AUC | Sensitivity | Specificity | J |
|---|---:|---:|---:|---:|---:|---:|
| SVM (RBF) | 0.319 | 0.982 | 0.979 | 93.29 % | **95.44 %** | **0.887** |
| Random Forest | 0.331 | **0.986** | **0.981** | **97.87 %** | 90.04 % | 0.879 |

The SVM gives the best balance. The Random Forest misses fewer atypical cells, which matters more for screening.

<p align="center">
  <img src="results/cytology/cytology_roc_pr_youden.png" width="85%" alt="ROC and PR curves">
</p>

Extra figures (all confusion matrices, ROC/PR for the four models, biomarker distributions) are in [`results/cytology/`](results/cytology/).

---

## Limitations and next steps

- **No clinical fusion.** Each module was validated on its own. Linking them to a risk score needs paired patient samples and ethics committee approval.
- **E-nose.** One run without replicates, nominal ppm (Mexico City is at ~783 hPa, so the real values are probably 7–29 % higher), cross-sensitivity to humidity, baseline drift and syringes that are not gas-tight. Next we want to repeat with more concentrations, other compounds (starting with trimethylamine) and different chamber volumes.
- **Cytology.** Superficial cells with pyknotic nuclei are the hardest to segment (nucleus DSC σ = 0.337). Staining also needs to be standardized before trying local clinical samples.
- `app.py` is still a placeholder for a future screening interface.

## Team

Universidad Nacional Autónoma de México, Facultad de Ciencias, Licenciatura en Física Biomédica.
Instrumentación Biomédica, grupo 3020, semester 2027-1.

- Arturo Arroyo
- Paola Canela
- Ariadna Paola Guzmán Morales

Instructors: Dr. José Eduardo Chairez Veloz and Dr. Alejandro Villareal López. TA: Misael Saúl Avila López.

## References

The full list is in the presentation. The main ones for the code:

- M. E. Plissiti *et al.*, "SIPaKMeD: A new dataset for feature and image based classification of normal and pathological cervical cells in Pap smear images," *Proc. IEEE ICIP*, 2018, pp. 3144–3148.
- R. M. Haralick, K. Shanmugam and I. Dinstein, "Textural features for image classification," *IEEE Trans. Syst., Man, Cybern.*, vol. SMC-3, no. 6, pp. 610–621, 1973.
- R. Amsel *et al.*, "Nonspecific vaginitis: Diagnostic criteria and microbial and epidemiologic associations," *Am. J. Med.*, vol. 74, no. 1, pp. 14–22, 1983.
- S. Chandiok *et al.*, "Screening for bacterial vaginosis: A novel application of artificial nose technology," *J. Clin. Pathol.*, vol. 50, no. 9, pp. 790–791, 1997.
