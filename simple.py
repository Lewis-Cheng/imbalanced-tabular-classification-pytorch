# import package 
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data import Subset
import csv

# Setting seeds
myseed=666
torch.manual_seed(myseed)
np.random.seed(myseed)

class EarlyStopper(object):
    def __init__(self, num_trials, save_path):
        self.num_trials = num_trials
        self.trial_counter = 0
        self.best_loss = 1000000.0
        self.save_path = save_path

    def is_continuable(self, model, loss):
        if loss < self.best_loss:
            self.best_loss = loss
            self.trial_counter = 0
            torch.save(model.state_dict(), self.save_path)
            return True
        elif self.trial_counter + 1 < self.num_trials:
            self.trial_counter += 1
            return True
        else:
            return False

def cal_loss(loader):
    pres = []
    labels = []
    for field, label in loader:
        field, label = field.float().to(device), label.float().to(device)
        prediction = model(field)
        loss = criterion(prediction, label)
        pres.append(torch.sigmoid(prediction))
        labels.append(label)
    pres = torch.cat(pres, dim=0)
    labels = torch.cat(labels, dim=0)
    return loss

def predict(test_loader, model):
    model.eval()
    pres = []
    with torch.no_grad():
        for field in test_loader:
            field = field.float().to(device)
            prediction = torch.sigmoid(model(field))
            pres.append(prediction)
    pres = torch.cat(pres, dim=0)
    return pres.cpu().detach().numpy()

class ReadDataset(Dataset):
    def __init__(self, path, is_test=False):
        super().__init__()
        self.is_test = is_test
        self.field = pd.read_csv(path, index_col=0)
        self.field.dropna(axis=0, how='any', inplace=True)
        assert not self.field.isnull().values.any()
        self.field = self.field.values
        if not is_test:
            self.label = self.field[:,-1]
            self.field = self.field[:,:-1]

    def __len__(self):
        return len(self.field)

    def __getitem__(self, item):
        field = self.field[item]
        if not self.is_test:
            label = self.label[item]
            return field, label
        return field

# IMPROVED ARCHITECTURE (Like the successful one)
class StableNet(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.batchnorm1 = nn.BatchNorm1d(input_dim)
        self.linear1 = nn.Linear(input_dim, 128)
        self.batchnorm2 = nn.BatchNorm1d(128)
        self.linear2 = nn.Linear(128, 64)
        self.batchnorm3 = nn.BatchNorm1d(64)
        self.linear3 = nn.Linear(64, 32)
        self.batchnorm4 = nn.BatchNorm1d(32)
        self.linear4 = nn.Linear(32, 1)
        self.relu = nn.LeakyReLU(0.1)  # LeakyReLU instead of ReLU

    def forward(self, x):
        x = self.batchnorm1(x)
        x = self.relu(self.linear1(x))
        x = self.batchnorm2(x)
        x = self.relu(self.linear2(x))
        x = self.batchnorm3(x)
        x = self.relu(self.linear3(x))
        x = self.batchnorm4(x)
        x = self.linear4(x)
        return x.squeeze()

# HYPERPARAMETERS (Adjusted like successful model)
batch_size = 1024
lr = 0.025  # Higher learning rate
split_ratio = 0.1  # Smaller validation split
epochs = 300
num_trials = 15  # Reduced early stopping patience

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Loading dataset (removed manual normalization - let BatchNorm handle it)
train_data = ReadDataset("./data/train.csv")
test_data = ReadDataset("./data/test.csv", is_test=True)

# Simple random split (like successful model)
dataset_size = len(train_data)
val_size = int(split_ratio * dataset_size)
train_size = dataset_size - val_size
train_data, val_data = torch.utils.data.random_split(train_data, [train_size, val_size])

print("Num of Samples: Train: {}, Validation: {}, Test: {}".format(len(train_data), len(val_data), len(test_data)))

# Calculate class distribution for train
train_labels = [train_data[i][1] for i in range(len(train_data))]
class_counts = np.bincount(np.array(train_labels).astype(int))
print(f"Class distribution: {class_counts}")

# DataLoaders
train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

# Model and optimizer
input_dim = train_data[0][0].shape[0]
model = StableNet(input_dim).to(device)

# Use BCELoss instead of FocalLoss (like successful model)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

# Warmup + Cosine annealing scheduler (like successful model)
def lr_lambda(epoch):
    if epoch < 10:
        return (epoch + 1) / 10  # warmup
    else:
        return 0.5 * (1 + np.cos(np.pi * (epoch - 10) / (epochs - 10)))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

model.train()
early_stopper = EarlyStopper(num_trials, "./model.pt")

print("\n=== STARTING IMPROVED TRAINING ===")
print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

best_metrics = {'f1': 0, 'precision': 0, 'recall': 0, 'accuracy': 0, 'threshold': 0.5, 'loss': float('inf')}
best_model_state = None

for epoch in range(epochs):
    model.train()
    total_loss = 0
    batch_count = 0
    
    for field, label in train_loader:
        field, label = field.float().to(device), label.float().to(device)
        
        prediction = model(field)
        loss = criterion(prediction, label)
        
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_value_(model.parameters(), clip_value=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        batch_count += 1
    
    avg_train_loss = total_loss / batch_count
    
    # Update learning rate
    scheduler.step()
    
    model.eval()
    val_predictions = []
    val_labels = []
    
    with torch.no_grad():
        for field, label in val_loader:
            field, label = field.float().to(device), label.float().to(device)
            prediction = torch.sigmoid(model(field))
            val_predictions.extend(prediction.cpu().numpy())
            val_labels.extend(label.cpu().numpy())
    
    val_predictions = np.array(val_predictions)
    val_labels = np.array(val_labels)
    
    val_loss_tensor = cal_loss(val_loader)
    val_loss = val_loss_tensor.item()
    
    # Calculate metrics with optimal threshold
    best_f1_epoch = 0
    best_threshold_epoch = 0.5
    best_accuracy_epoch = 0
    thresholds = np.linspace(0.05, 0.95, 19)
    
    for threshold in thresholds:
        preds = (val_predictions >= threshold).astype(int)
        tp = np.sum((preds == 1) & (val_labels == 1))
        fp = np.sum((preds == 1) & (val_labels == 0))
        fn = np.sum((preds == 0) & (val_labels == 1))
        tn = np.sum((preds == 0) & (val_labels == 0))
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)
        
        if f1 > best_f1_epoch:
            best_f1_epoch = f1
            best_threshold_epoch = threshold
            best_precision_epoch = precision
            best_recall_epoch = recall
            best_accuracy_epoch = accuracy
    
    current_lr = optimizer.param_groups[0]['lr']
    print(f"Epoch {epoch:3d}: Train Loss: {avg_train_loss:.4f}, Val Loss: {val_loss:.4f}, "
          f"Acc: {best_accuracy_epoch:.4f}, F1: {best_f1_epoch:.4f}, Precision: {best_precision_epoch:.4f}, Recall: {best_recall_epoch:.4f}, LR: {current_lr:.6f}")
    
    if val_loss < best_metrics['loss']:
        best_metrics['loss'] = val_loss
        best_metrics['f1'] = best_f1_epoch
        best_metrics['precision'] = best_precision_epoch
        best_metrics['recall'] = best_recall_epoch
        best_metrics['accuracy'] = best_accuracy_epoch
        best_metrics['threshold'] = best_threshold_epoch
        best_model_state = model.state_dict().copy()
        torch.save(model.state_dict(), "./model.pt")
    
    if not early_stopper.is_continuable(model, val_loss_tensor):
        print("Early stopping triggered!")
        break

# Load best model
if best_model_state is not None:
    model.load_state_dict(best_model_state)

model.eval()

# Final prediction
test_predictions = predict(test_loader, model)
test_predict_binary = (test_predictions >= best_metrics['threshold']).astype(int)

print(f"\n=== FINAL RESULTS ===")
print(f"Best Val Loss: {best_metrics['loss']:.4f}")
print(f"Best Accuracy: {best_metrics['accuracy']:.4f}")
print(f"Best F1: {best_metrics['f1']:.4f}")
print(f"Best Precision: {best_metrics['precision']:.4f}")
print(f"Best Recall: {best_metrics['recall']:.4f}")
print(f"Optimal Threshold: {best_metrics['threshold']:.3f}")
print(f"Test predictions - Class 0: {np.sum(test_predict_binary == 0)}, Class 1: {np.sum(test_predict_binary == 1)}")

def save_pred(preds, file):
    print('Saving results to {}'.format(file))
    with open(file, 'w') as fp:
        writer = csv.writer(fp)
        writer.writerow(['id', 'tested_positive'])
        for i, p in enumerate(preds):
            writer.writerow([i, p])

save_pred([int(x) for x in test_predict_binary], 'prediction.csv')