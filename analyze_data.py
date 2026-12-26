import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import StratifiedKFold

# Load the data
train_data = pd.read_csv("./data/train.csv", index_col=0)
test_data = pd.read_csv("./data/test.csv", index_col=0)

# Basic data info
print("\nTraining Data Info:")
print("-" * 50)
print(train_data.info())
print("\nSample of training data:")
print(train_data.head())

# Check class distribution
if 'tested_positive' in train_data.columns:
    positive_ratio = train_data['tested_positive'].mean()
    print(f"\nClass distribution:")
    print(f"Positive cases: {positive_ratio:.2%}")
    print(f"Negative cases: {1-positive_ratio:.2%}")

# Feature statistics
print("\nFeature Statistics:")
print("-" * 50)
feature_cols = train_data.columns[:-1] if 'tested_positive' in train_data.columns else train_data.columns
feature_stats = train_data[feature_cols].describe()
print(feature_stats)

# Calculate feature correlations
corr_matrix = train_data[feature_cols].corr()
print("\nTop feature correlations:")
print("-" * 50)
# Get the most correlated pairs of features
corr_pairs = []
for i in range(len(corr_matrix.columns)):
    for j in range(i):
        if abs(corr_matrix.iloc[i, j]) > 0.5:  # threshold for correlation
            corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))
            
corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)
for feat1, feat2, corr in corr_pairs[:10]:  # top 10 correlations
    print(f"{feat1} -- {feat2}: {corr:.3f}")

# Save plots
plt.figure(figsize=(15, 10))
sns.heatmap(corr_matrix, cmap='coolwarm', center=0)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.close()

# Test K-fold CV
print("\nTesting 5-fold stratified cross-validation split:")
print("-" * 50)
if 'tested_positive' in train_data.columns:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=666)
    for fold, (train_idx, val_idx) in enumerate(skf.split(train_data[feature_cols], train_data['tested_positive'])):
        train_fold = train_data.iloc[train_idx]
        val_fold = train_data.iloc[val_idx]
        print(f"Fold {fold+1}:")
        print(f"Train size: {len(train_fold)}, Validation size: {len(val_fold)}")
        print(f"Train positive ratio: {train_fold['tested_positive'].mean():.2%}")
        print(f"Validation positive ratio: {val_fold['tested_positive'].mean():.2%}\n")