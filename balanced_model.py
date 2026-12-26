# import package 
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, WeightedRandomSampler
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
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
        # Adding a slightly deeper network with batch norm
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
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

def calculate_class_weights(labels):
    total = len(labels)
    pos_weight = total / (2 * np.sum(labels))  # weight for positive class
    neg_weight = total / (2 * (total - np.sum(labels)))  # weight for negative class
    weights = torch.FloatTensor([neg_weight if label == 0 else pos_weight for label in labels])
    return weights

def train_epoch(model, train_loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    predictions = []
    actuals = []
    
    for field, label in train_loader:
        field, label = field.float().to(device), label.float().to(device)
        optimizer.zero_grad()
        prediction = model(field)
        loss = criterion(prediction, label)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        total_loss += loss.item()
        
        predictions.extend((prediction >= 0.5).cpu().numpy())
        actuals.extend(label.cpu().numpy())
    
    train_acc = np.mean(np.array(predictions) == np.array(actuals))
    pos_pred_ratio = np.mean(predictions)
    return total_loss / len(train_loader), train_acc, pos_pred_ratio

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
            predictions.extend((prediction >= 0.5).cpu().numpy())
            labels.extend(label.cpu().numpy())
    
    predictions = np.array(predictions)
    labels = np.array(labels)
    accuracy = np.mean(predictions == labels)
    pos_pred_ratio = np.mean(predictions)
    return total_loss / len(val_loader), accuracy, pos_pred_ratio

def predict(test_loader, model, device, threshold=0.5):
    model.eval()
    predictions = []
    raw_preds = []
    with torch.no_grad():
        for field in test_loader:
            field = field.float().to(device)
            prediction = model(field)
            raw_preds.extend(prediction.cpu().numpy())
    
    # Use provided threshold
    raw_preds = np.array(raw_preds)
    predictions = (raw_preds >= threshold).astype(int)
    return predictions, raw_preds

def save_pred(preds, file):
    print('Saving results to {}'.format(file))
    with open(file, 'w') as fp:
        writer = csv.writer(fp)
        writer.writerow(['id', 'tested_positive'])
        for i, p in enumerate(preds):
            writer.writerow([i, int(p)])

def find_best_threshold(val_preds, val_labels):
    best_f1 = 0
    best_threshold = 0.5
    for threshold in np.arange(0.1, 0.9, 0.05):
        binary_preds = (val_preds >= threshold).astype(int)
        tp = np.sum((binary_preds == 1) & (val_labels == 1))
        fp = np.sum((binary_preds == 1) & (val_labels == 0))
        fn = np.sum((binary_preds == 0) & (val_labels == 1))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold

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
    
    # Calculate class weights for weighted sampling
    class_weights = calculate_class_weights(train_dataset.label)
    
    # Initialize k-fold cross-validation
    kfold = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=myseed)
    
    # Lists to store the performance metrics
    fold_thresholds = []
    fold_models = []
    fold_raw_preds = []
    fold_labels = []
    
    # Perform k-fold cross-validation
    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_dataset.field, train_dataset.label)):
        print(f'\nFold {fold + 1}/{args.n_splits}')
        print('-' * 50)
        
        # Create weighted sampler for training data
        train_weights = class_weights[train_idx]
        train_sampler = WeightedRandomSampler(train_weights, len(train_idx), replacement=True)
        val_sampler = SubsetRandomSampler(val_idx)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=train_sampler)
        val_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=val_sampler)
        
        # Initialize model and optimizer
        input_dim = train_dataset.field.shape[1]
        model = SimpleNet(input_dim).to(device)
        
        # Use weighted BCE loss
        pos_weight = torch.tensor([class_weights[1] / class_weights[0]]).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
        
        best_val_loss = float('inf')
        patience = 10
        patience_counter = 0
        
        # Training loop for this fold
        for epoch in range(args.epochs):
            train_loss, train_acc, train_pos_ratio = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, val_pos_ratio = validate(model, val_loader, criterion, device)
            
            scheduler.step(val_loss)
            
            print(f"Epoch {epoch+1}/{args.epochs}")
            print(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, Pos%: {train_pos_ratio:.2%}")
            print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, Pos%: {val_pos_ratio:.2%}")
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), f'model_fold_{fold}.pt')
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered after {epoch + 1} epochs")
                    break
        
        # Load the best model for this fold
        model.load_state_dict(torch.load(f'model_fold_{fold}.pt'))
        
        # Get validation predictions for threshold optimization
        val_preds = []
        val_labels = []
        model.eval()
        with torch.no_grad():
            for field, label in val_loader:
                field = field.float().to(device)
                pred = model(field)
                val_preds.extend(pred.cpu().numpy())
                val_labels.extend(label.numpy())
        
        # Find best threshold for this fold
        best_threshold = find_best_threshold(np.array(val_preds), np.array(val_labels))
        print(f"Best threshold for fold {fold + 1}: {best_threshold:.3f}")
        
        fold_thresholds.append(best_threshold)
        fold_models.append(model)
        fold_raw_preds.extend(val_preds)
        fold_labels.extend(val_labels)
    
    # Calculate final threshold as average of fold thresholds
    final_threshold = np.mean(fold_thresholds)
    print(f"\nFinal threshold: {final_threshold:.3f}")
    
    # Use all trained models for ensemble prediction on test set
    test_dataset = ReadDataset("./data/test.csv", feature_extractor=feature_extractor, is_test=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Ensemble prediction
    all_raw_predictions = []
    for model in fold_models:
        model.eval()
        _, raw_preds = predict(test_loader, model, device)
        all_raw_predictions.append(raw_preds)
    
    # Average raw predictions and apply threshold
    ensemble_raw_predictions = np.mean(all_raw_predictions, axis=0)
    ensemble_predictions = (ensemble_raw_predictions >= final_threshold).astype(int)
    
    # Print prediction statistics
    pos_ratio = np.mean(ensemble_predictions)
    print(f"\nPrediction Statistics:")
    print(f"Positive predictions: {np.sum(ensemble_predictions)}")
    print(f"Negative predictions: {len(ensemble_predictions) - np.sum(ensemble_predictions)}")
    print(f"Positive ratio: {pos_ratio:.2%}")
    
    # Save predictions
    pred_file = f"prediction_balanced_cv_{args.n_splits}fold_lr_{args.lr:.5f}.csv"
    save_pred(ensemble_predictions, pred_file)

if __name__ == "__main__":
    main()