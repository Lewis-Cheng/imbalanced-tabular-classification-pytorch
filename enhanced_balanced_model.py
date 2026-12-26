# import package 
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from sklearn.preprocess# Select the best model based on validation loss
best_model = select_best_model(best_models, best_val_losses)
print(f"Selected model from fold {np.argmin(best_val_losses)} with validation loss {min(best_val_losses):.4f}")

# Predicting on the test set using the best single model
test_predict = make_prediction(best_model, test_loader)

def save_pred(preds, file):
    print('Saving results to {}'.format(file))
    positive_count = sum(preds)
    print(f"Total positive predictions: {positive_count}")
    
    with open(file, 'w') as fp:
        writer = csv.writer(fp)
        writer.writerow(['id', 'tested_positive'])
        for i, p in enumerate(preds):
            writer.writerow([i, p])
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
import csv

# Setting seeds
myseed = 666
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
        field, label = field.float(), label.float()
        prediction = model(field)
        pres.append(prediction)
        labels.append(label)
    pres = torch.cat(pres, dim=0)
    labels = torch.cat(labels, dim=0)
    loss = criterion(pres, labels)
    return loss

def predict(test_loader, model):
    pres = []
    for field in test_loader:
        field = field.float()
        prediction = model(field)
        pres.append(prediction)
    pres = torch.cat(pres, dim=0)
    return pres.detach().numpy()

class ReadDataset(Dataset):
    def __init__(self, path, is_test=False, scaler=None):
        super().__init__()
        self.is_test = is_test
        self.field = pd.read_csv(path, index_col=0)
        self.field.dropna(axis=0, how='any', inplace=True)
        assert not self.field.isnull().values.any()
        
        # Separate features and target BEFORE feature engineering
        if not is_test:
            self.label = self.field.iloc[:, -1].values
            self.field = self.field.iloc[:, :-1]  # Remove target from features
        
        # Minimal feature engineering to prevent overfitting
        self.add_polynomial_features()  # Only squared terms
        
        # Standardization without PCA to preserve feature information
        if scaler is None:
            self.scaler = StandardScaler()
            self.field = pd.DataFrame(self.scaler.fit_transform(self.field), columns=self.field.columns)
        else:
            self.scaler = scaler
            self.field = pd.DataFrame(self.scaler.transform(self.field), columns=self.field.columns)
        
        self.field = self.field.astype(np.float32)
        if not is_test:
            self.label = self.label.astype(np.float32)

    def add_polynomial_features(self):
        numerical_cols = self.field.select_dtypes(include=['float64', 'int64']).columns
        for col in numerical_cols:
            self.field[f"{col}_squared"] = self.field[col] ** 2
    
    def add_interaction_features(self):
        numerical_cols = self.field.select_dtypes(include=['float64', 'int64']).columns[:5]
        for i in range(len(numerical_cols)):
            for j in range(i+1, len(numerical_cols)):
                col1, col2 = numerical_cols[i], numerical_cols[j]
                self.field[f"{col1}_{col2}_interaction"] = self.field[col1] * self.field[col2]

    def __len__(self):
        return len(self.field)

    def __getitem__(self, item):
        field = self.field[item]
        if not self.is_test:
            label = self.label[item]
            return field, label
        return field

class Net(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        # Simpler architecture with less parameters
        self.layer1 = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.layer2 = nn.Sequential(
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.output = nn.Sequential(
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.output(x)
        return x.squeeze()

def calculate_class_weights(dataset):
    labels = []
    for _, label in dataset:
        labels.append(label)
    labels = torch.tensor(labels)
    class_counts = torch.bincount(labels.long())
    total = len(labels)
    weights = total / (2 * class_counts)
    return weights

class WeightedBCELoss(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.weights = weights

    def forward(self, output, target):
        loss = -(self.weights[target.long()] * (target * torch.log(output + 1e-7) + 
                (1 - target) * torch.log(1 - output + 1e-7)))
        return loss.mean()

# hyper-parameters
batch_size = 128  # Smaller batch size for better generalization
epochs = 30  # Fewer epochs to prevent overfitting
num_trials = 5  # Fewer trials since we're using simpler model
lr = 0.001  # Lower learning rate for stability

# Loading dataset
train_data = ReadDataset("./data/train.csv")
test_data = ReadDataset("./data/test.csv", is_test=True, scaler=train_data.scaler)

# K-fold Cross Validation
k_folds = 5
kfold = KFold(n_splits=k_folds, shuffle=True, random_state=myseed)
best_models = []
best_val_losses = []

for fold, (train_ids, val_ids) in enumerate(kfold.split(train_data)):
    print(f'FOLD {fold}')
    print('--------------------------------')

    # Sample elements randomly from a given list of ids, no replacement.
    train_subsampler = torch.utils.data.SubsetRandomSampler(train_ids)
    val_subsampler = torch.utils.data.SubsetRandomSampler(val_ids)

    train_loader = DataLoader(train_data, batch_size=batch_size, sampler=train_subsampler)
    val_loader = DataLoader(train_data, batch_size=batch_size, sampler=val_subsampler)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    input_dim = train_data[0][0].shape[0]
    model = Net(input_dim)
    
    # Calculate class weights for this fold
    fold_weights = calculate_class_weights([train_data[i] for i in train_ids])
    criterion = WeightedBCELoss(fold_weights)
    
    # Improved optimizer with better learning rate and momentum
    optimizer = torch.optim.Adam(params=model.parameters(), lr=lr, weight_decay=1e-5)
    
    # Initialize early stopping
    early_stopper = EarlyStopper(num_trials, f"model_fold_{fold}.pt")
    
    model.train()
    best_val_loss = float('inf')
    
    # Training
    for epoch in range(epochs):
        model.train()
        for field, label in train_loader:
            field, label = field.float(), label.float()
            optimizer.zero_grad()
            prediction = model(field)
            loss = criterion(prediction, label)
            loss.backward()
            optimizer.step()

        # Validation phase
        model.eval()
        with torch.no_grad():
            val_loss = cal_loss(val_loader)
            print(f"Fold {fold}, Epoch {epoch}, Validation Loss: {val_loss:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            
            if not early_stopper.is_continuable(model, val_loss):
                print(f"Early stopping triggered for fold {fold}")
                break
    
    # Load the best model for this fold
    model.load_state_dict(torch.load(f"model_fold_{fold}.pt"))
    best_models.append(model)
    best_val_losses.append(best_val_loss)

# Use the best model for prediction
def select_best_model(models, val_losses):
    best_model_idx = np.argmin(val_losses)
    return models[best_model_idx]

def make_prediction(model, loader):
    model.eval()
    with torch.no_grad():
        predictions = predict(loader, model)
        return predictions >= 0.5

# Predicting on the test set using ensemble with adjusted threshold
test_predict = ensemble_predict(best_models, test_loader, target_positives=350)

def save_pred(preds, file):
    print('Saving results to {}'.format(file))
    positive_count = sum(preds)
    print(f"Total positive predictions: {positive_count}")
    
    with open(file, 'w') as fp:
        writer = csv.writer(fp)
        writer.writerow(['id', 'tested_positive'])
        for i, p in enumerate(preds):
            writer.writerow([i, p])

save_pred([int(x) for x in test_predict], 'prediction.csv')