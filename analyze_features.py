import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Load the data
train_data = pd.read_csv("./data/train.csv", index_col=0)
X = train_data.iloc[:, :-1]  # Features
y = train_data.iloc[:, -1]   # Labels

# Scale the features
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA without limiting components
pca = PCA()
X_pca = pca.fit_transform(X_scaled)

# Calculate explained variance ratio
explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance_ratio = np.cumsum(explained_variance_ratio)

print("PCA Analysis:")
print("-" * 50)
print(f"Original number of features: {X.shape[1]}")
print("\nExplained variance by top 10 components:")
for i, var in enumerate(explained_variance_ratio[:10], 1):
    print(f"PC{i}: {var:.4f} ({cumulative_variance_ratio[i-1]:.4f} cumulative)")

# Plot explained variance ratio
plt.figure(figsize=(10, 5))
plt.plot(range(1, len(explained_variance_ratio) + 1), cumulative_variance_ratio, 'bo-')
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance Ratio')
plt.title('PCA Explained Variance')
plt.grid(True)
plt.savefig('pca_analysis.png')
plt.close()

# Feature importance analysis
feature_importance = pd.DataFrame(
    abs(pca.components_[:5]), 
    columns=X.columns
)

print("\nTop 5 most important features for first 3 principal components:")
for i in range(3):
    important_features = pd.Series(abs(pca.components_[i]), index=X.columns)
    print(f"\nPC{i+1} important features:")
    print(important_features.nlargest(5))

# Correlation with target
correlations = []
for i in range(min(10, X_pca.shape[1])):
    corr = np.corrcoef(X_pca[:, i], y)[0, 1]
    correlations.append(abs(corr))

print("\nCorrelation of first 10 PCs with target:")
for i, corr in enumerate(correlations, 1):
    print(f"PC{i}: {corr:.4f}")

# Original feature correlation with target
original_correlations = X.corrwith(pd.Series(y)).abs().sort_values(ascending=False)
print("\nTop 10 original features correlation with target:")
print(original_correlations.head(10))

# Save correlations to file
with open('feature_analysis.txt', 'w') as f:
    f.write("Original Feature Correlations with Target:\n")
    f.write(original_correlations.to_string())
    f.write("\n\nPCA Component Correlations with Target:\n")
    for i, corr in enumerate(correlations, 1):
        f.write(f"PC{i}: {corr:.4f}\n")