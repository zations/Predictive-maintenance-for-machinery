import numpy as np
import torch
import joblib
import json
import os
from sklearn.preprocessing import StandardScaler
from models.training.train_autoencoder import compute_reconstruction_errors
from models.lstm_autoencoder import LSTMAutoencoder
from models.training.train_autoencoder import train_model, compute_loss

# ==============================
# 1️⃣ Load Dataset
# ==============================

print("Loading windowed dataset...")
X = np.load(r"C:\Users\pavit\programing\Machinery_anomaly_detection\X_windows.npy")

# ==============================
# 2️⃣ Temporal Split
# ==============================

# print("Max:", X.max())
# print("Min:", X.min())
# print("Any NaN:", np.isnan(X).any())
# print("Any NaN in raw windows:", np.isnan(X).any())
# print("Total NaNs:", np.isnan(X).sum())



print("Total NaNs:", np.isnan(X).sum())

nan_indices = np.argwhere(np.isnan(X))
print("First 10 NaN positions:")
print(nan_indices[:10])

n = len(X)
train_end = int(0.7 * n)
val_end   = int(0.85 * n)

X_train = X[:train_end]
X_val   = X[train_end:val_end]
X_test  = X[val_end:]

scaler = StandardScaler()
scaler.fit(X_train.reshape(-1, X_train.shape[-1]))

# 3️⃣ Transform all sets using SAME scaler
X_train = scaler.transform(
    X_train.reshape(-1, X_train.shape[-1])
).reshape(X_train.shape)

X_val = scaler.transform(
    X_val.reshape(-1, X_val.shape[-1])
).reshape(X_val.shape)

X_test = scaler.transform(
    X_test.reshape(-1, X_test.shape[-1])
).reshape(X_test.shape)

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
X_val   = torch.tensor(X_val, dtype=torch.float32)
X_test  = torch.tensor(X_test, dtype=torch.float32)

print("Train shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

print("Total test windows:", len(X_test))
# ==============================
# 3️⃣ Initialize Model
# ==============================

n_features = X_train.shape[2]

model = LSTMAutoencoder(
    n_features=n_features,
    hidden_size=64
)

# ==============================
# 4️⃣ Train Model
# ==============================

model = train_model(model, X_train, X_val)

# ==============================
# 5️⃣ Evaluate Model
# ==============================

train_errors = compute_reconstruction_errors(model, X_train)

# Define threshold using training distribution
k = 3
threshold = train_errors.mean() + k * train_errors.std()

# Compute test errors separately
test_errors = compute_reconstruction_errors(model, X_test)

anomalies = test_errors > threshold


print("Train error mean:", train_errors.mean())
print("Train error std :", train_errors.std())

print("Test error mean :", test_errors.mean())
print("Test error min  :", test_errors.min())
print("Test error max  :", test_errors.max())

print("Threshold       :", threshold)

print("Anomaly ratio   :", anomalies.sum() / len(X_test))
print("==============================================\n")


train_loss=compute_loss(model, X_train, batch_size=64)
val_loss=compute_loss(model, X_val, batch_size=64)

print("Anomaly Threshold:", threshold)
print("Detected anomalies in test set:", anomalies.sum())
print("Final Train Loss:", train_loss)
print("Final Validation Loss:", val_loss)

model.eval()
with torch.no_grad():
    recon = model(X_test)

test_errors = ((X_test - recon) ** 2).mean(dim=(1,2)).cpu().numpy()

# find anomaly indices
import numpy as np

anomaly_indices = np.where(test_errors > threshold)[0]

print("First anomaly indices:")
print(anomaly_indices[:20])

print("Total detected anomalies:", len(anomaly_indices))


# ================================
# SENSOR LEVEL ANOMALY ANALYSIS
# ================================

feature_names = [
"engine_rpm",
"engine_torque",
"fuel_rate",
"pump_pressure",
"pump_flow",
"oil_temperature",
"cylinder_pressure",
"load",
"vibration_rms"
]

# compute error per sensor

model.eval()

with torch.no_grad():
    recon_train = model(X_train)

feature_errors = (X_train - recon_train) ** 2
feature_errors = feature_errors.mean(dim=1).cpu().numpy()

sensor_thresholds = feature_errors.mean(axis=0) + 2*feature_errors.std(axis=0)

np.save("models/sensor_thresholds.npy", sensor_thresholds)

# for idx in anomaly_indices[:36]:

#     sensor_error = feature_errors[idx]

#     print("Anomaly window:", idx)

#     for i,err in enumerate(sensor_error):

#         if err > sensor_thresholds[i]:
#             print("   Faulty sensor:", feature_names[i], " error:", err)

#     print("---------------------")

# ==============================
# 6️⃣ Save Model
# ==============================


# ==============================
# 6️⃣ Save Model + Pipeline Components
# ==============================

save_dir = "models"

os.makedirs(save_dir, exist_ok=True)

# 1️⃣ Save model weights
torch.save(model.state_dict(), os.path.join(save_dir, "lstm_autoencoder.pth"))

# 2️⃣ Save scaler
joblib.dump(scaler, os.path.join(save_dir, "scaler.pkl"))

# 3️⃣ Save anomaly threshold
# np.save(os.path.join(save_dir, "threshold.npy"), threshold)

# 4️⃣ Save feature names
with open(os.path.join(save_dir, "feature_names.json"), "w") as f:
    json.dump(feature_names, f)

print("\nModel and pipeline components saved successfully.")
print("Saved files:")
print(" - models/lstm_autoencoder.pth")
print(" - models/scaler.pkl")
print(" - models/threshold.npy")
print(" - models/feature_names.json")
