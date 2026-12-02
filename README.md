# Breast Cancer Wisconsin — Tumor Classification

A Machine Learning classification project built with **scikit-learn** to distinguish **benign** from **malignant** breast tumors using the **Breast Cancer Wisconsin (Diagnostic)** dataset.

> **Academic Context:** End-of-subject Machine Learning project (*Projet de Fin de Matière — Apprentissage automatique*), **Université de Monastir – Institut Supérieur d'Informatique de Mahdia (ISIMa)**, Academic Year 2026–2027.

---

## Project Structure

```text
.
├── Copy_of_Breast_Cancer_Machine_Learning.ipynb   # Full ML workflow (EDA, tuning, evaluation, export)
├── breast_cancer_model.pkl                        # Saved best model (SVM pipeline + feature names via joblib)
├── predict.py                                     # Standalone CLI & Python inference script
└── README.md                                      # Project documentation
```

---

## Dataset

Loaded directly from `sklearn.datasets.load_breast_cancer()`:
- **Samples:** 569 observations (0 missing values, 0 duplicates)
- **Features:** 30 numeric cell nucleus features (`mean`, `error`, and `worst` measurements for radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension)
- **Target (`diagnosis`):**
  - `0` — **Malignant:** 212 samples (37.26%)
  - `1` — **Benign:** 357 samples (62.74%)

---

## Methodology

1. **Exploratory Data Analysis (EDA):** Descriptive statistics, missing-value/duplicate checks, class distribution, `mean radius` histogram, and 30×30 correlation heatmap.
2. **Train/Test Split:** 80% training (455 samples) / 20% testing (114 samples) using `train_test_split(..., stratify=y, random_state=42)`.
3. **Hyperparameter Tuning:** 5-fold `StratifiedKFold(shuffle=True, random_state=42)` with `GridSearchCV` optimizing **`f1_macro`**. Scaling (`StandardScaler`) is encapsulated inside `Pipeline` for distance/linear models to prevent data leakage.
4. **Models Compared:**
   - Logistic Regression
   - Decision Tree
   - Support Vector Machine (SVM)
   - K-Nearest Neighbors (KNN)

---

## Model Performance

| Model | Best Parameters | CV `f1_macro` | Train Accuracy | Test Accuracy | Test `f1_macro` | Malignant Recall (Test) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (Selected)** | `C=0.1, kernel='linear', gamma='scale'` | 0.9739 | 0.9846 | **0.9825** | **0.9812** | **0.98** |
| **Logistic Regression** | `C=0.1` | **0.9811** | 0.9868 | 0.9737 | 0.9716 | 0.95 |
| **KNN** | `n_neighbors=3, weights='uniform', metric='manhattan'` | 0.9693 | 0.9846 | 0.9649 | 0.9619 | 0.93 |
| **Decision Tree** | `max_depth=None, min_samples_leaf=4, min_samples_split=10` | 0.9345 | 0.9758 | 0.9123 | 0.9066 | 0.90 |

On the 114-sample test set, the selected **SVM** pipeline correctly classifies **112 / 114** cases (1 false negative, 1 false positive).

---

## Algorithm Ranking

Ranked by test set accuracy and overall classification results (on 114 test samples):

1. **🥇 1st — Support Vector Machine (SVM)**
   - **Test Accuracy:** `98.25%` (`112 / 114` correct) | **Test F1-macro:** `0.9812`
   - Best generalization across both classes (`Malignant` F1: `0.98`, `Benign` F1: `0.99`) with only 1 false negative and 1 false positive. Selected and saved as the final model.
2. **🥈 2nd — Logistic Regression**
   - **Test Accuracy:** `97.37%` (`111 / 114` correct) | **Test F1-macro:** `0.9716`
   - Achieved the highest 5-fold CV `f1_macro` (`0.9811`) and strong test performance (`Malignant` F1: `0.96`, `Benign` F1: `0.98`), trailing SVM by 1 test sample.
3. **🥉 3rd — K-Nearest Neighbors (KNN)**
   - **Test Accuracy:** `96.49%` (`110 / 114` correct) | **Test F1-macro:** `0.9619`
   - Solid performance using Manhattan distance (`k=3`), with 3 false negatives on `Malignant` (`Malignant` Recall: `0.93`).
4. **4th — Decision Tree**
   - **Test Accuracy:** `91.23%` (`104 / 114` correct) | **Test F1-macro:** `0.9066`
   - Lowest test performance with noticeable overfitting (`97.58%` train vs. `91.23%` test accuracy) and higher error rate (`Malignant` F1: `0.88`).

---

## Using the Saved Model

### Option 1: Using `predict.py` (Recommended)

Run predictions directly from the command line using `predict.py`:

```bash
# Test on a built-in dataset sample (index 0–568)
python predict.py --sample 0

# Predict from a JSON file (dict of 30 feature names or list of 30 numbers)
python predict.py --json sample.json
```

Or import `predict_tumor` in your own Python code:

```python
from predict import predict_tumor

# Accepts a dict of 30 feature names, a pandas Series, or a list of 30 floats
result = predict_tumor(your_30_features)  # Returns "Malignant" or "Benign"
```

### Option 2: Loading `breast_cancer_model.pkl` Directly

`breast_cancer_model.pkl` is serialized with **`joblib`** (not `pickle`) and contains a dictionary with `'model'` (the fitted `Pipeline`) and `'feature_names'`.

```python
import joblib
import pandas as pd

# Load model bundle (trained with scikit-learn 1.6.1)
model_data = joblib.load("breast_cancer_model.pkl")
model = model_data["model"]
feature_names = list(model_data["feature_names"])

# Example: predict from a dictionary or list of 30 feature values
# sample = {name: value for name, value in zip(feature_names, values)}
# df_input = pd.DataFrame([sample], columns=feature_names)
# pred = model.predict(df_input)[0]
# label = "Malignant" if pred == 0 else "Benign"
```

### Dependencies

- Python 3.x
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn` (originally serialized with `1.6.1`)
- `joblib`

---

## Authors & Supervision

- **Authors:** Karoui Islem, Maherzi Yosr, Majbri Youssef
- **Supervisor:** Khenissi Raoudha

---

## Disclaimer

This project is an **educational Machine Learning tool** and is **not intended to replace a medical diagnosis** performed by a qualified healthcare professional.

## 📜 License
MIT License. Created by [Youssef Majbri](https://github.com/YoussefM-AI).

