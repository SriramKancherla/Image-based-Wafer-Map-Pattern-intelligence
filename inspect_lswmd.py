# ===============================
# Compatibility fix for old pandas pickles
# ===============================
import sys
import pandas as pd

import pandas.core.indexes as _indexes
sys.modules["pandas.indexes"] = _indexes

# ===============================
# Load LSWMD (Python2-safe pickle)
# ===============================
import pickle
import numpy as np
import matplotlib.pyplot as plt

with open("LSWMD.pkl", "rb") as f:
    data = pickle.load(f, encoding="latin1")

print("✅ LSWMD loaded successfully")
print("Type:", type(data))
print("Columns:", data.columns)

# ===============================
# Access correct columns
# ===============================
wafer_maps = data["waferMap"]
labels = data["failureType"]

print("Total wafers:", len(wafer_maps))
print("Single wafer shape:", wafer_maps.iloc[0].shape)
print("First label:", labels.iloc[0])

# ===============================
# Visualize one wafer map
# ===============================
plt.imshow(wafer_maps.iloc[0], cmap="gray")
plt.title(f"Failure Type: {labels.iloc[0]}")
plt.colorbar()
plt.show()

# ===============================
# Save SAFE version (recommended)
# ===============================
np.save("LSWMD.npy", data, allow_pickle=True)
print("✅ Saved safe copy as LSWMD.npy")
