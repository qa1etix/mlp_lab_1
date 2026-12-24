import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from model import MLP
from train import train_one_epoch

device = torch.device(
    "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
)

BEST_BATCH_SIZE = 64
BEST_THRESHOLD = 0.5
BEST_EPOCHS = 16
BEST_LR = 1e-3
BEST_WEIGHT_DECAY = 1e-4
BEST_OPTIMIZER = torch.optim.Adam

BEST_MODEL_KWARGS = {
    "hidden_dims": [128, 64],
    "useBatchNorm1d": True,
    "BatchNorm1dBeforeActivation": True,
    "dropout_rate": 0.3,
    "activation_cls": nn.ReLU,
}

train_df = pd.read_csv("data/train_df.csv")
test_data = pd.read_csv("data/test_df.csv")
p_ids = pd.read_csv("data/p_ids.csv")  

Y_full = train_df["Transported"].astype(int).values
train_data = train_df.drop(columns=["Transported"])

combined = pd.concat([train_data, test_data], keys=["train", "test"])
combined_encoded = pd.get_dummies(combined, drop_first=True, dtype=int)

X_full = combined_encoded.xs("train").values
X_kaggle_test = combined_encoded.xs("test").values

scaler = StandardScaler()
X_full_scaled = scaler.fit_transform(X_full)
X_test_scaled = scaler.transform(X_kaggle_test)

full_loader = DataLoader(
    TensorDataset(
        torch.tensor(X_full_scaled, dtype=torch.float32),
        torch.tensor(Y_full, dtype=torch.float32).unsqueeze(1),
    ),
    batch_size=BEST_BATCH_SIZE,
    shuffle=True,
)

model = MLP(input_dim=X_full_scaled.shape[1], **BEST_MODEL_KWARGS).to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = BEST_OPTIMIZER(
    model.parameters(), lr=BEST_LR, weight_decay=BEST_WEIGHT_DECAY
)

for epoch in range(BEST_EPOCHS):
    loss = train_one_epoch(model, full_loader, criterion, optimizer, device)

model.eval()
with torch.no_grad():
    test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
    probs = torch.sigmoid(model(test_tensor)).cpu().numpy().flatten()

predictions = probs >= BEST_THRESHOLD

submission = pd.DataFrame({
    "PassengerId": p_ids["PassengerId"],
    "Transported": predictions,
})

submission.to_csv("data/submission.csv", index=False)
