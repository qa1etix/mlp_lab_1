import torch.nn as nn
import torch
from cv_loaders import get_cv_loaders
from model import MLP
from train import cv, find_best_threshold
import pandas as pd

device = torch.device(
    "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
)

y_true = pd.read_csv("data/train_df.csv")["Transported"].astype(int).values

tests = [
    (
        "Модель (2 слоя) AdamW",
        {"batch_size": 64},
        {"hidden_dims": [128, 64], "useBatchNorm1d": True, "BatchNorm1dBeforeActivation": False, "dropout_rate": 0.2},
        {"lr": 1e-3, "epochs": 16, "optimizer_": torch.optim.AdamW},
    ),
]

for name, data_kwargs, model_kwargs, train_kwargs in tests:
    loaders = get_cv_loaders(**data_kwargs)

    mean_acc, oof_preds = cv(
        cv_loaders=loaders,
        model_cls=MLP,
        model_kwargs=model_kwargs,
        device=device,
        **train_kwargs,
    )
    best_thresh, oof_acc = find_best_threshold(y_true, oof_preds)
    print(f"[{name}]")
    print(f"Точность на кросс-валидации (порог 0.5): {mean_acc:.4f}")
    print(f"Лучший порог: {best_thresh:.2f} -> Точность out of fold: {oof_acc:.4f}")

