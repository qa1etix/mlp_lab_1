import torch
import torch.nn as nn
from model import MLP
from cv_loaders import get_cv_loaders
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    for bx, by in loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(bx)
    return total_loss / len(loader.dataset)

def evaluate(model, loader, device):
    model.eval()
    probs_list, targets_list = [], []
    with torch.no_grad():
        for bx, by in loader:
            bx = bx.to(device)
            probs = torch.sigmoid(model(bx)).cpu().numpy()
            probs_list.append(probs)
            targets_list.append(by.numpy())

    probs = np.vstack(probs_list).flatten()
    targets = np.vstack(targets_list).flatten()
    acc = accuracy_score(targets, (probs >= 0.5).astype(int))
    return acc, probs

def cv(
        cv_loaders,
        model_cls,
        model_kwargs,
        lr=1e-3,
        weight_decay = 1e-4,
        epochs = 25,
        device = "xpu",
        optimizer_ = torch.optim.Adam
):
    fold_accuracies = []
    oof_preds = None
    for fold, train_loader, val_loader, val_index in cv_loaders:
        if oof_preds is None:
            total_samples = len(train_loader.dataset) + len(val_loader.dataset)
            oof_preds = np.zeros(total_samples)

        input_dim = next(iter(train_loader))[0].shape[1]
        model = model_cls(input_dim=input_dim, **model_kwargs).to(device)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = optimizer_(model.parameters(), lr=lr, weight_decay=weight_decay)

        best_acc = 0
        best_probs = None

        for epoch in range(epochs):
            train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_acc, val_probs = evaluate(model, val_loader, device)

            if val_acc > best_acc:
                best_acc = val_acc
                best_probs = val_probs

        fold_accuracies.append(best_acc)
        oof_preds[val_index] = best_probs

    return np.mean(fold_accuracies), oof_preds

def find_best_threshold(y_true, oof_preds, start=0.30, end=0.7, step=0.01):
    best_thresh = 0.5
    best_acc = 0.0

    for thresh in np.arange(start, end, step):
        preds = (oof_preds >= thresh).astype(int)
        acc = accuracy_score(y_true, preds)
        if acc > best_acc:
            best_acc = acc
            best_thresh = thresh

    return round(float(best_thresh), 4), best_acc