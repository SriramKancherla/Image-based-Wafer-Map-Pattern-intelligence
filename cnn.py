# =========================================================
# CNN for LSWMD Wafer Defect Classification (80/20 Split)
# FIXED failureType encoding
# =========================================================

# ---------- Compatibility fix for old pandas pickles ----------
import sys
import pandas as pd
import pandas.core.indexes as _indexes
sys.modules["pandas.indexes"] = _indexes

# ---------- Standard imports ----------
import pickle
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

# =========================================================
# 1. Load dataset
# =========================================================
with open("LSWMD.pkl", "rb") as f:
    data = pickle.load(f, encoding="latin1")

print("✅ Dataset loaded")
print("Columns:", data.columns)

# =========================================================
# 2. Clean failureType column (CRITICAL FIX)
# =========================================================
def clean_failure_type(x):
    """
    Ensures failureType is a STRING, not ndarray/list
    """
    if isinstance(x, (list, tuple, np.ndarray)):
        if len(x) == 0:
            return "None"
        return str(x[0])
    return str(x)

data["failureType"] = data["failureType"].apply(clean_failure_type)

print("Unique failure types:", data["failureType"].unique())

# =========================================================
# 3. Resize wafer maps to fixed size
# =========================================================
TARGET_SIZE = 52

def resize_wafer_map(wm):
    return cv2.resize(
        wm.astype(np.float32),
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

X = np.stack(data["waferMap"].apply(resize_wafer_map).values)
y = data["failureType"].values

# Normalize
X = X / X.max()

# Add channel dimension → (N, 1, H, W)
X = X[:, None, :, :]

# =========================================================
# 4. Encode labels (NOW SAFE)
# =========================================================
le = LabelEncoder()
y_enc = le.fit_transform(y)

np.save("label_classes.npy", le.classes_)
print("Classes:", le.classes_)

# =========================================================
# 5. Train / Test split (80/20, stratified)
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_enc,
    test_size=0.2,
    random_state=42,
    stratify=y_enc
)

print("Train samples:", X_train.shape[0])
print("Test samples:", X_test.shape[0])

# =========================================================
# 6. PyTorch Dataset
# =========================================================
class WaferDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_ds = WaferDataset(X_train, y_train)
test_ds  = WaferDataset(X_test, y_test)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False)

# =========================================================
# 7. CNN Model
# =========================================================
class WaferCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

# =========================================================
# 8. Training setup
# =========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

model = WaferCNN(num_classes=len(le.classes_)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# =========================================================
# 9. Training loop
# =========================================================
EPOCHS = 10

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for Xb, yb in train_loader:
        Xb, yb = Xb.to(device), yb.to(device)

        optimizer.zero_grad()
        outputs = model(Xb)
        loss = criterion(outputs, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {total_loss:.4f}")

# =========================================================
# 10. Evaluation
# =========================================================
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for Xb, yb in test_loader:
        Xb = Xb.to(device)
        outputs = model(Xb)
        preds = outputs.argmax(dim=1).cpu().numpy()

        y_pred.extend(preds)
        y_true.extend(yb.numpy())

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=le.classes_))

# =========================================================
# 11. Confusion Matrix
# =========================================================
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix (80/20 split)")
plt.colorbar()
plt.xticks(range(len(le.classes_)), le.classes_, rotation=45)
plt.yticks(range(len(le.classes_)), le.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.show()

# =========================================================
# 12. Save model
# =========================================================
torch.save(model.state_dict(), "wafer_cnn_80_20.pth")
print("✅ Model saved as wafer_cnn_80_20.pth")
