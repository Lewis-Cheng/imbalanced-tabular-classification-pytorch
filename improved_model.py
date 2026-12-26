import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader, random_split, WeightedRandomSampler
import torch
import torch.nn as nn
import csv

myseed = 666
torch.manual_seed(myseed)
np.random.seed(myseed)

class ReadDataset(Dataset):
    def __init__(self, path, is_test=False):
        super().__init__()
        self.is_test = is_test
        self.field = pd.read_csv(path, index_col=0)
        self.field.dropna(axis=0, how='any', inplace=True)
        assert not self.field.isnull().values.any()
        self.field = self.field.values
        if not is_test:
            self.label = self.field[:, -1]
            self.field = self.field[:, :-1]

    def __len__(self):
        return len(self.field)

    def __getitem__(self, item):
        field = self.field[item]
        if not self.is_test:
            label = self.label[item]
            return field, label
        return field

class Net(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.batchnorm1 = nn.BatchNorm1d(input_dim)
        self.linear1 = nn.Linear(input_dim, 256)  # Increased capacity
        self.dropout1 = nn.Dropout(0.3)
        self.batchnorm2 = nn.BatchNorm1d(256)
        self.linear2 = nn.Linear(256, 128)
        self.dropout2 = nn.Dropout(0.3)
        self.batchnorm3 = nn.BatchNorm1d(128)
        self.linear3 = nn.Linear(128, 64)
        self.dropout3 = nn.Dropout(0.2)
        self.batchnorm4 = nn.BatchNorm1d(64)
        self.linear4 = nn.Linear(64, 1)
        self.relu = nn.LeakyReLU(0.1)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        x = self.batchnorm1(x)
        x = self.relu(self.linear1(x))
        x = self.dropout1(x)
        x = self.batchnorm2(x)
        x = self.relu(self.linear2(x))
        x = self.dropout2(x)
        x = self.batchnorm3(x)
        x = self.relu(self.linear3(x))
        x = self.dropout3(x)
        x = self.batchnorm4(x)
        x = self.sig(self.linear4(x))
        return x.squeeze()

class EarlyStopper:
    def __init__(self, num_trials, save_path):
        self.num_trials = num_trials
        self.trial_counter = 0
        self.best_loss = float('inf')
        self.save_path = save_path

    def is_continuable(self, model, val_loss):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.trial_counter = 0
            torch.save(model.state_dict(), self.save_path)
            return True
        else:
            self.trial_counter += 1
            if self.trial_counter >= self.num_trials:
                return False
            return True

def calculate_metrics(predictions, labels, threshold=0.5):
    """Calculate accuracy, precision, recall, and F1 score"""
    preds_binary = (predictions >= threshold).astype(int)
    labels_binary = labels.astype(int)
    
    tp = np.sum((preds_binary == 1) & (labels_binary == 1))
    fp = np.sum((preds_binary == 1) & (labels_binary == 0))
    fn = np.sum((preds_binary == 0) & (labels_binary == 1))
    tn = np.sum((preds_binary == 0) & (labels_binary == 0))
    
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    
    return accuracy, precision, recall, f1

def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for field, label in loader:
            field, label = field.float().to(device), label.float().to(device)
            pred = model(field)
            loss = criterion(pred, label)
            total_loss += loss.item() * field.size(0)
            
            all_predictions.extend(pred.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
    
    avg_loss = total_loss / len(loader.dataset)
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    # Calculate metrics with optimal threshold
    best_f1 = 0
    best_threshold = 0.5
    thresholds = np.linspace(0.05, 0.95, 19)
    
    for threshold in thresholds:
        accuracy, precision, recall, f1 = calculate_metrics(all_predictions, all_labels, threshold)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
            best_accuracy = accuracy
            best_precision = precision
            best_recall = recall
    
    model.train()
    return avg_loss, best_accuracy, best_precision, best_recall, best_f1, best_threshold

def predict(test_loader, model, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for field in test_loader:
            field = field.float().to(device)
            pred = model(field)
            preds.append(pred.cpu())
    return torch.cat(preds, dim=0).numpy()

def save_pred(preds, file):
    print('Saving results to {}'.format(file))
    with open(file, 'w') as fp:
        writer = csv.writer(fp)
        writer.writerow(['id', 'tested_positive'])
        for i, p in enumerate(preds):
            writer.writerow([i, p])

def create_balanced_sampler(dataset):
    """Create a sampler that balances class distribution"""
    # Get labels from the dataset
    labels = []
    for i in range(len(dataset)):
        _, label = dataset[i]
        labels.append(label)
    
    labels = np.array(labels)
    
    # Calculate class weights for balanced sampling
    class_counts = np.bincount(labels.astype(int))
    class_weights = 1. / torch.tensor(class_counts, dtype=torch.float)
    
    # Assign weights to each sample
    sample_weights = class_weights[labels.astype(int)]
    
    # Create weighted random sampler
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    return sampler

class FocalLoss(nn.Module):
    """Focal loss to handle class imbalance - focuses on hard examples"""
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCELoss(reduction='none')

    def forward(self, inputs, targets):
        bce_loss = self.bce(inputs, targets)
        pt = torch.exp(-bce_loss)  # prevents nans when pt=0
        focal_loss = self.alpha * (1-pt)**self.gamma * bce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class CombinedLoss(nn.Module):
    """Combined focal loss with L2 penalty for label 0"""
    def __init__(self, focal_alpha=1, focal_gamma=2, l2_penalty_weight=0.01):
        super().__init__()
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.l2_penalty_weight = l2_penalty_weight

    def forward(self, pred, target):
        # Calculate focal loss
        focal = self.focal_loss(pred, target)
        
        # Add L2 penalty for label 0 samples (reduced weight)
        label_0_mask = (target == 0).float()
        l2_penalty = (pred ** 2) * label_0_mask * self.l2_penalty_weight
        
        total_loss = focal + l2_penalty.mean()
        return total_loss

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Improved Hyperparameters
    batch_size = 512  # Smaller batch size for better generalization
    lr = 0.001  # Lower learning rate
    epochs = 200
    num_trials = 25  # More patience
    save_path = "./best_model.pt"
    l2_lambda = 1e-5  # Reduced weight decay
    label_0_l2_penalty = 0.01  # Reduced L2 penalty for label 0

    # Load data
    full_train = ReadDataset("./data/train.csv")
    test_data = ReadDataset("./data/test.csv", is_test=True)

    # Split train/val with stratification (manual)
    val_ratio = 0.1
    # Create stratified split manually
    labels = np.array([full_train[i][1] for i in range(len(full_train))])
    
    # Get indices for each class
    class_1_indices = np.where(labels == 1)[0]
    class_0_indices = np.where(labels == 0)[0]
    
    # Split each class separately
    np.random.shuffle(class_1_indices)
    np.random.shuffle(class_0_indices)
    
    val_1_size = int(val_ratio * len(class_1_indices))
    val_0_size = int(val_ratio * len(class_0_indices))
    
    val_indices = (
        list(class_1_indices[:val_1_size]) + 
        list(class_0_indices[:val_0_size])
    )
    train_indices = (
        list(class_1_indices[val_1_size:]) + 
        list(class_0_indices[val_0_size:])
    )
    
    train_data = torch.utils.data.Subset(full_train, train_indices)
    val_data = torch.utils.data.Subset(full_train, val_indices)

    # Create balanced sampler for training
    train_sampler = create_balanced_sampler(train_data)
    
    train_loader = DataLoader(train_data, batch_size=batch_size, sampler=train_sampler)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    input_dim = full_train[0][0].shape[0]
    model = Net(input_dim).to(device)
    
    # Use Focal Loss + L2 penalty instead of weighted BCE
    criterion = CombinedLoss(
        focal_alpha=0.75,  # Slight preference for positive class
        focal_gamma=2,     # Moderate focusing parameter
        l2_penalty_weight=label_0_l2_penalty
    )
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=l2_lambda)

    # Improved learning rate scheduler
    def lr_lambda(epoch):
        if epoch < 5:
            return (epoch + 1) / 5  # warmup
        elif epoch < 50:
            return 1.0
        else:
            return 0.5 * (1 + np.cos(np.pi * (epoch - 50) / (epochs - 50)))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Training loop
    early_stopper = EarlyStopper(num_trials, save_path)
    print("Start training...")
    
    # Print class distribution info
    train_labels = [train_data[i][1] for i in range(len(train_data))]
    train_labels = np.array(train_labels)
    class_counts = np.bincount(train_labels.astype(int))
    print(f"Training set class distribution: {class_counts}")
    print(f"L2 penalty weight for label 0: {label_0_l2_penalty}")
    print(f"Using Focal Loss with alpha=0.75, gamma=2")
    
    best_metrics = {
        'loss': float('inf'),
        'accuracy': 0,
        'precision': 0,
        'recall': 0,
        'f1': 0,
        'threshold': 0.5
    }
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for field, label in train_loader:
            field, label = field.float().to(device), label.float().to(device)
            pred = model(field)
            loss = criterion(pred, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # Validation with full metrics
        val_loss, val_acc, val_precision, val_recall, val_f1, val_threshold = evaluate(
            model, val_loader, criterion, device
        )
        scheduler.step()

        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch:3d} | Train Loss: {epoch_loss/len(train_loader):.4f} | "
                  f"Val Loss: {val_loss:.4f} | F1: {val_f1:.4f} | "
                  f"Precision: {val_precision:.4f} | Recall: {val_recall:.4f}")

        # Update best metrics
        if val_f1 > best_metrics['f1']:  # Now tracking best F1 instead of loss
            best_metrics['loss'] = val_loss
            best_metrics['accuracy'] = val_acc
            best_metrics['precision'] = val_precision
            best_metrics['recall'] = val_recall
            best_metrics['f1'] = val_f1
            best_metrics['threshold'] = val_threshold
            # Save when we get better F1
            torch.save(model.state_dict(), save_path)

        if not early_stopper.is_continuable(model, val_loss):
            print(f"Early stopping at epoch {epoch}")
            break

    # Load best model
    model.load_state_dict(torch.load(save_path, weights_only=True))
    
    # Final evaluation with best model
    final_loss, final_acc, final_precision, final_recall, final_f1, final_threshold = evaluate(
        model, val_loader, criterion, device
    )
    
    print(f"\n=== FINAL VALIDATION RESULTS ===")
    print(f"Best Val Loss: {best_metrics['loss']:.4f}")
    print(f"Best Accuracy: {best_metrics['accuracy']:.4f} ({best_metrics['accuracy']*100:.2f}%)")
    print(f"Best F1 Score: {best_metrics['f1']:.4f}")
    print(f"Best Precision: {best_metrics['precision']:.4f}")
    print(f"Best Recall: {best_metrics['recall']:.4f}")
    print(f"Optimal Threshold: {best_metrics['threshold']:.3f}")

    # Predict test set
    test_pred_probs = predict(test_loader, model, device)
    test_pred_binary = (test_pred_probs >= best_metrics['threshold']).astype(int)
    
    print(f"\n=== TEST PREDICTION DISTRIBUTION ===")
    print(f"Class 0: {np.sum(test_pred_binary == 0)}")
    print(f"Class 1: {np.sum(test_pred_binary == 1)}")

    save_pred(test_pred_binary, 'prediction.csv')
    print("✅ Prediction saved to prediction.csv")