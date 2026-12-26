# Imbalanced Tabular Binary Classification with PyTorch

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MLP%20%26%20CV-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-PCA%20%7C%20Scaling%20%7C%20CV-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-EDA%20%26%20Features-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)

An iterative machine-learning study tackling **severely imbalanced tabular binary classification** (~17:1 negative-to-positive ratio) with PyTorch neural networks. The project progresses systematically from exploratory data analysis and baseline MLPs to PCA dimensionality reduction, class-weighted loss functions, polynomial/interaction feature engineering, 5-fold stratified cross-validation, and F1-oriented decision-threshold tuning.

---

## Dataset Overview

| Split | Rows | Columns | Details |
|---|---:|---:|---|
| `data/train.csv` | 14,971 | 42 | 40 anonymized numeric features (`F1`–`F40`), ID, binary `Target` |
| `data/test.csv` | 9,982 | 41 | 40 features (`F1`–`F40`) + ID |

- **Class distribution:** `Target = 0`: **14,144 (94.48%)** vs `Target = 1`: **827 (5.52%)** (~17.1:1 imbalance).
- Because naive accuracy rewards predicting all zeros (~94.5%), model evaluation focuses on **ROC-AUC**, **F1-score**, **Precision**, and **Recall**.
- **Top correlated features with `Target`** (from `feature_analysis.txt`):
  `F39` (0.2307) · `F28` (0.1401) · `F40` (0.1383) · `F26` (0.1080) · `F4` (0.1020) · `F33` (0.0306) · `F7` (0.0208)

---

## Methodology & Experiment Progression

1. **Exploratory Data Analysis** (`analyze_data.py`, `analyze_features.py`, `check_distribution.py`): Inspect missingness, skewness, feature correlations, and PCA variance retention.
2. **Baseline Pipeline** (`Baseline.ipynb`, `hw.py`, `check.py`): Starter PyTorch MLP with standard preprocessing and early stopping.
3. **Class-Balanced Modeling** (`balanced_model.py`): Adds `RobustScaler`, PCA (95% retained variance), and inverse-frequency class weights.
4. **Feature Engineering** (`enhanced_balanced_model.py`): Generates polynomial and pairwise interaction features on top predictors with early stopping.
5. **Cross-Validation & Threshold Tuning** (`cv_model.py`, `kfold_mlp_classifier.py`): 5-fold stratified cross-validation with per-fold probability threshold optimization to balance precision and recall.
6. **Stabilized Architecture** (`improved_model.py`, `simple.py`): Refined regularization and threshold calibration achieving the strongest validation F1 and ROC-AUC.

---

## Results

### 5-Fold Cross-Validation (`cross_validation_results.csv`)

| Fold | Tuned Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | Positive Ratio |
|:---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.302 | 0.8868 | 0.2659 | 0.5647 | 0.3616 | 0.8125 | 0.1205 |
| 2 | 0.326 | 0.9038 | 0.2407 | 0.5259 | 0.3302 | 0.8099 | 0.0985 |
| 3 | 0.342 | 0.8975 | 0.2797 | 0.5118 | 0.3617 | 0.7700 | 0.1039 |
| 4 | 0.351 | 0.9045 | 0.2990 | 0.5148 | 0.3783 | 0.7985 | 0.0972 |
| 5 | 0.375 | 0.9095 | 0.3394 | 0.5082 | 0.4070 | 0.8192 | 0.0915 |
| **Mean** | **0.339** | **0.9004** | **0.2849** | **0.5251** | **0.3678** | **0.8020** | **0.1023** |

### Best Stabilized Model (`simple_results.csv`)

| Model | Threshold | Validation F1 | Validation ROC-AUC | Positive Predictions |
|---|---:|---:|---:|---:|
| `Final` (`simple.py`) | 0.90 | **0.4646** | **0.8296** | 329 |

---

## Visual Analysis

| Feature Correlation Heatmap | PCA Variance Analysis |
|---|---|
| ![Correlation Heatmap](correlation_heatmap.png) | ![PCA Analysis](pca_analysis.png) |

![Enhanced Training Metrics](enhanced_training_metrics.png)

---

## Repository Structure

```text
imbalanced-tabular-classification-pytorch/
├── data/
│   ├── train.csv                    # 14,971 labeled training rows
│   └── test.csv                     # 9,982 test rows
├── Baseline.ipynb                   # Starter notebook
├── analyze_data.py                  # Dataset summary & EDA
├── analyze_features.py              # Correlation & feature inspection
├── check_distribution.py            # Target/feature distribution checks
├── check.py / hw.py                 # Utility & starter training scripts
├── balanced_model.py                # PCA + RobustScaler + class-weighted MLP
├── enhanced_balanced_model.py       # Polynomial & interaction features + MLP
├── improved_model.py                # Tuned PyTorch classifier with metric suite
├── cv_model.py                      # 5-fold CV with threshold tuning
├── kfold_mlp_classifier.py          # K-fold MLP pipeline (StandardScaler + early stop)
├── simple.py                        # Final stabilized model (0.8296 AUC)
├── cross_validation_results.csv     # Saved 5-fold CV metrics
├── simple_results.csv               # Saved best model metrics
├── feature_analysis.txt             # Correlation ranking against Target
├── *.png                            # Generated EDA & training visualizations
└── HW1.pptx                         # Project presentation slides
```

---

## How to Run

```bash
git clone https://github.com/Lewis-Cheng/imbalanced-tabular-classification-pytorch.git
cd imbalanced-tabular-classification-pytorch

pip install torch numpy pandas scikit-learn matplotlib seaborn

# 1. Exploratory feature analysis
python analyze_data.py
python analyze_features.py

# 2. Run training variants
python balanced_model.py
python cv_model.py
python simple.py
```

---

## Notes
- Large model checkpoints (`*.pt`) and intermediate prediction CSVs are excluded from version control via `.gitignore`.
- Authored by [Lewis Cheng](https://github.com/Lewis-Cheng).
