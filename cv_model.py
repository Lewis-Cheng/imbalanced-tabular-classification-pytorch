# import package 
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
import csv
import argparse
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA

# Setting seeds
myseed = 666
torch.manual_seed(myseed)
np.random.seed(myseed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

class FeatureExtractor:
    def __init__(self, use_pca=True, n_components=0.95):
        self.scaler = RobustScaler()
        self.pca = PCA(n_components=n_components) if use_pca else None
        self.use_pca = use_pca
        
    def fit(self, data):
        scaled_data = self.scaler.fit_transform(data)
        if self.use_pca:
            transformed_data = self.pca.fit_transform(scaled_data)
            print(f"Number of components selected: {self.pca.n_components_}")
            print(f"Explained variance ratio: {sum(self.pca.explained_variance_ratio_):.4f}")
            return transformed_data
        return scaled_data
    
    def transform(self, data):
        scaled_data = self.scaler.transform(data)
        if self.use_pca:
            return self.pca.transform(scaled_data)
        return scaled_data

class ReadDataset(Dataset):
    def __init__(self, path, feature_extractor=None, is_test=False):
        super().__init__()
        self.is_test = is_test
        self.field = pd.read_csv(path, index_col=0)
        self.field.dropna(axis=0, how='any', inplace=True)
        assert not self.field.isnull().values.any()
        
        if not is_test:
            self.label = self.field.iloc[:, -1].values
            self.field = self.field.iloc[:, :-1]
            
            if feature_extractor is None:
                self.feature_extractor = FeatureExtractor(use_pca=True)
                self.field = self.feature_extractor.fit(self.field)
            else:
                self.feature_extractor = feature_extractor
                self.field = self.feature_extractor.transform(self.field)
        else:
            if feature_extractor is not None:
                self.field = feature_extractor.transform(self.field)
            
        if not isinstance(self.field, np.ndarray):
            self.field = self.field.values

    def __len__(self):
        return len(self.field)

    def __getitem__(self, item):
        field = self.field[item]
        if not self.is_test:
            label = self.label[item]
            return field, label
        return field

class SimpleNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        # Simple architecture optimized for binary classification
        self.model = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
                
    def forward(self, x):
        return self.model(x).squeeze()

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for field, label in train_loader:
        field, label = field.float().to(device), label.float().to(device)
        optimizer.zero_grad()
        prediction = model(field)
        loss = criterion(prediction, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)

def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    predictions = []
    labels = []
    with torch.no_grad():
        for field, label in val_loader:
            field, label = field.float().to(device), label.float().to(device)
            prediction = model(field)
            loss = criterion(prediction, label)
            total_loss += loss.item()
            predictions.extend(prediction.cpu().numpy())
            labels.extend(label.cpu().numpy())
    
    predictions = np.array(predictions)
    labels = np.array(labels)
    accuracy = np.mean((predictions >= 0.5) == labels)
    return total_loss / len(val_loader), accuracy

def predict(test_loader, model, device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for field in test_loader:
            field = field.float().to(device)
            prediction = model(field)
            predictions.extend(prediction.cpu().numpy())
    return np.array(predictions)

def save_pred(preds, file):
    print('Saving results to {}'.format(file))
    with open(file, 'w') as fp:
        writer = csv.writer(fp)
        writer.writerow(['id', 'tested_positive'])
        for i, p in enumerate(preds):
            writer.writerow([i, int(p >= 0.5)])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--n_splits', type=int, default=5, help='Number of cross-validation folds')
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load the full training dataset
    train_dataset = ReadDataset("./data/train.csv")
    feature_extractor = train_dataset.feature_extractor
    
    # Initialize k-fold cross-validation
    kfold = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=myseed)
    
    # Lists to store the performance metrics
    fold_val_losses = []
    fold_val_accuracies = []
    fold_models = []
    
    # Perform k-fold cross-validation
    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_dataset.field, train_dataset.label)):
        print(f'\nFold {fold + 1}/{args.n_splits}')
        print('-' * 50)
        
        # Create data loaders for this fold
        train_sampler = SubsetRandomSampler(train_idx)
        val_sampler = SubsetRandomSampler(val_idx)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler)
        val_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=val_sampler)
        
        # Initialize model and optimizer
        input_dim = train_dataset.field.shape[1]
        model = SimpleNet(input_dim).to(device)
        criterion = nn.BCELoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        
        # Training loop for this fold
        best_val_loss = float('inf')
        best_val_accuracy = 0
        patience = 10
        patience_counter = 0
        
        for epoch in range(args.epochs):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_accuracy = validate(model, val_loader, criterion, device)
            
            print(f"Epoch {epoch+1}/{args.epochs}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.4f}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_accuracy = val_accuracy
                patience_counter = 0
                # Save the best model for this fold
                torch.save(model.state_dict(), f'model_fold_{fold}.pt')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered after {epoch + 1} epochs")
                    break
        
        # Load the best model for this fold
        model.load_state_dict(torch.load(f'model_fold_{fold}.pt'))
        fold_val_losses.append(best_val_loss)
        fold_val_accuracies.append(best_val_accuracy)
        fold_models.append(model)
        
        print(f"\nFold {fold + 1} Results:")
        print(f"Best Validation Loss: {best_val_loss:.4f}")
        print(f"Best Validation Accuracy: {best_val_accuracy:.4f}")
    
    # Print overall cross-validation results
    print("\nCross-validation Results:")
    print("-" * 50)
    print(f"Mean Validation Loss: {np.mean(fold_val_losses):.4f} ± {np.std(fold_val_losses):.4f}")
    print(f"Mean Validation Accuracy: {np.mean(fold_val_accuracies):.4f} ± {np.std(fold_val_accuracies):.4f}")
    
    # Use all trained models for ensemble prediction on test set
    test_dataset = ReadDataset("./data/test.csv", feature_extractor=feature_extractor, is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Ensemble prediction
    all_predictions = []
    for model in fold_models:
        model.eval()
        predictions = predict(test_loader, model, device)
        all_predictions.append(predictions)
    
    # Average predictions from all models
    ensemble_predictions = np.mean(all_predictions, axis=0)
    
    # Save predictions
    pred_file = f"prediction_cv_{args.n_splits}fold_lr_{args.lr:.5f}.csv"
    save_pred(ensemble_predictions, pred_file)

if __name__ == "__main__":
    main()