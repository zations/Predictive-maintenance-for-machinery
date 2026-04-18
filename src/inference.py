import numpy as np
import torch
import joblib
import json
import os

from models.lstm_autoencoder import LSTMAutoencoder

# ======================================
# 1️⃣ Load Windowed Dataset
# ======================================

print("Loading new windowed dataset...")

X = np.load(r"C:\Users\pavit\programing\Machinery_anomaly_detection\excavator_cycle_5.npy")

print("Dataset shape:", X.shape)

# ======================================
# 2️⃣ Load Saved Pipeline Components
# ======================================

print("\nLoading saved model components...")

# Load scaler
scaler = joblib.load(r"models/scaler.pkl")

# Load global anomaly threshold
threshold = np.load(r"models/threshold.npy")

# Load sensor thresholds
sensor_thresholds = np.load(r"models/sensor_thresholds.npy")

# Load feature names
with open("models/feature_names.json") as f:
    feature_names = json.load(f)

print("Loaded scaler, thresholds and feature names.")

# ======================================
# 3️⃣ Apply SAME Scaling (No Refit)
# ======================================

print("\nScaling dataset using trained scaler...")

X_scaled = scaler.transform(
    X.reshape(-1, X.shape[-1])
).reshape(X.shape)

X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

print("Scaled dataset shape:", X_tensor.shape)

# ======================================
# 4️⃣ Load Trained Model
# ======================================

print("\nLoading trained model weights...")

n_features = X_tensor.shape[2]

model = LSTMAutoencoder(
    n_features=n_features,
    hidden_size=64
)

model.load_state_dict(
    torch.load("models/lstm_autoencoder.pth")
)

model.eval()

print("Model loaded successfully.")

# ======================================
# 5️⃣ Run Inference
# ======================================

print("\nRunning anomaly detection...")

with torch.no_grad():
    recon = model(X_tensor)

# Window reconstruction error
errors = ((X_tensor - recon) ** 2).mean(dim=(1,2)).cpu().numpy()

anomalies = errors > threshold

print("\nThreshold:", threshold)
print("Detected anomalies:", anomalies.sum())
print("Total windows:", len(errors))
print("Anomaly ratio:", anomalies.sum()/len(errors))

# ======================================
# 6️⃣ Get Anomaly Indices
# ======================================

anomaly_indices = np.where(anomalies)[0]

print("\nFirst anomaly indices:")
print(anomaly_indices[:20])

# ======================================
# 7️⃣ Sensor-Level Contribution
# ======================================

print("\nAnalyzing sensor contributions...\n")

feature_errors = (X_tensor - recon) ** 2
feature_errors = feature_errors.mean(dim=1).cpu().numpy()

for idx in anomaly_indices:

    sensor_error = feature_errors[idx]

    print("Anomaly window:", idx)

    for i, err in enumerate(sensor_error):

        # Compare with sensor-specific threshold
        if err > sensor_thresholds[i]:

            print(
                "Faulty sensor:",
                feature_names[i],
                "| error:",
                round(err,4),
                "| threshold:",
                round(sensor_thresholds[i],4)
            )

    print("---------------------------")

print("\nAnalysis completed.")