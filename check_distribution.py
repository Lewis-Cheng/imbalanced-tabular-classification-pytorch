import pandas as pd
import numpy as np

# Load training data
train_data = pd.read_csv("./data/train.csv", index_col=0)
positive_count = train_data.iloc[:, -1].sum()
total_count = len(train_data)

print("\nTraining Data Distribution:")
print("-" * 50)
print(f"Total samples: {total_count}")
print(f"Positive samples: {positive_count}")
print(f"Positive ratio: {positive_count/total_count:.2%}")

# Load your predictions
try:
    predictions = pd.read_csv("prediction_cv_5fold_lr_0.00100.csv")  # adjust filename if needed
    pred_positive_count = predictions['tested_positive'].sum()
    print("\nPrediction Distribution:")
    print("-" * 50)
    print(f"Total predictions: {len(predictions)}")
    print(f"Positive predictions: {pred_positive_count}")
    print(f"Positive ratio in predictions: {pred_positive_count/len(predictions):.2%}")
except:
    print("\nNo prediction file found. Please run the model first.")