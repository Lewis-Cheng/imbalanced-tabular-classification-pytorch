# import package 
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data import random_split
import csv

# Setting seeds
myseed=666
torch.manual_seed(myseed)
# if you use numpy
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
    def __init__(self, path, is_test=False):
        super().__init__()
        self.is_test = is_test
        self.field = pd.read_csv(path, index_col=0)
        # print(self.field.head(3))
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

class Net(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 64)
        self.bc1n = nn.BatchNorm1d(input_dim)
        self.dropout = nn.Dropout(0.2)
        self.linear1 = nn.Linear(64, 1)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        x = self.linear(x)
        x = self.sig(x).squeeze()
        return x

# hyper-parameters
# your batch size
batch_size = 256
# your learning rate
lr = 0.006
# a parameter used for splitting train and validation set
split_ratio = 0.25
# maximum training epochs
epochs = 50
# early stop step in training
num_trials = 10
# path for your trained model
save_path = "./model.pt"
# path for your predictions
test_path = "predictions.txt"

# Loading dataset
train_data = ReadDataset("./data/train.csv")
test_data = ReadDataset("./data/test.csv", is_test=True)
len_train = len(train_data)


split_num = [int(len_train*split_ratio), len_train-int(len_train*split_ratio)]
train_data, val_data = random_split(
                            dataset=train_data,
                            lengths=split_num,
                            generator=torch.Generator().manual_seed(myseed)
                        )
print("Num of Samples: Train: {}, Validation: {}, Test: {}".format(len(train_data), len(val_data), len(test_data)))

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

# Loss
criterion = nn.BCELoss()
input_dim = train_data[0][0].shape[0] 
model = Net(input_dim)
# your optimizer
optimizer = torch.optim.SGD(
        params=model.parameters(), lr=lr)

model.train()
early_stopper = EarlyStopper(num_trials, save_path)


# Training
for epoch in range(epochs):
    for field, label in train_loader:
        field, label = field.float(), label.float()
        prediction = model(field)
        loss = criterion(prediction,label)
        model.zero_grad()
        loss.backward()
        optimizer.step()

    # calculate validation
    val_loss = cal_loss(val_loader)
    print("Validation Result: {}".format(val_loss))
    if not early_stopper.is_continuable(model, loss):
        break

# predicting on the test set
model.eval()
test_predict = predict(test_loader, model)>=0.5
print("Test predictions: ", ([int(x) for x in test_predict]))

def save_pred(preds, file):
    print('Saving results to {}'.format(file))
    with open(file, 'w') as fp:
        writer = csv.writer(fp)
        writer.writerow(['id', 'tested_positive'])
        for i, p in enumerate(preds):
            writer.writerow([i, p])
save_pred([int(x) for x in test_predict], 'prediction.csv')         # save prediction file to pred.csv