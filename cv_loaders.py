import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, TensorDataset
import torch
import numpy as np

def get_cv_loaders(
        batch_size      : int = 32, 
        train_data_path : str = "data/train_df.csv", 
        test_data_path  : str = "data/test_df.csv", 
        scaler_cls = StandardScaler
    ):

    train_df = pd.read_csv(train_data_path)
    test_data  = pd.read_csv(test_data_path)

    Y = train_df["Transported"].astype(int).values
    train_data = train_df.drop(columns=["Transported"])

    combined = pd.concat([train_data, test_data], keys=['train', 'test'])
    combined_encoded = pd.get_dummies(combined, drop_first=True, dtype=int)

    X_full = combined_encoded.xs('train').values
    X_KAGGLE_TEST = combined_encoded.xs('test')

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train_index, val_index) in enumerate(skf.split(X_full, Y)):
        X_train, y_train = X_full[train_index], Y[train_index]
        X_val, y_val = X_full[val_index], Y[val_index]

        scaler = scaler_cls()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)

        train_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_train_scaled, dtype=torch.float32),
                torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
            ),
            batch_size = batch_size,
            shuffle = True
        )
        val_loader = DataLoader(
            TensorDataset(
                torch.tensor(X_val_scaled, dtype=torch.float32),
                torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)
            ),
            batch_size = batch_size,
            shuffle=False
        )
        yield fold, train_loader, val_loader, val_index