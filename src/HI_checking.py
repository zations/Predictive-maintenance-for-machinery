import numpy as np
import pandas as pd
import torch
import joblib
import matplotlib.pyplot as plt

from models.lstm_autoencoder import LSTMAutoencoder

# ======================================
# Load Dataset (.npy windowed data)
# ======================================

X_windows = np.load(r"C:\Users\pavit\programing\Machinery_anomaly_detection\excavator_cycle_1.npy")

cycle_number = 1   # change this for each dataset

print("Loaded dataset shape:", X_windows.shape)

# Convert to tensor
X_tensor = torch.tensor(X_windows, dtype=torch.float32)

# ======================================
# Model configuration
# ======================================

sensor_columns = [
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

# ======================================
# Load model
# ======================================

model = LSTMAutoencoder(
    n_features=len(sensor_columns),
    hidden_size=64
)

model.load_state_dict(torch.load(r"C:\Users\pavit\programing\Machinery_anomaly_detection\src\models\lstm_autoencoder.pth"))
model.eval()

# ======================================
# Run Model
# ======================================

with torch.no_grad():
    recon = model(X_tensor)

# Reconstruction error
errors = ((X_tensor - recon) ** 2).mean(dim=(1,2)).cpu().numpy()

# ======================================
# Compute Health Index
# ======================================

error_min = errors.min()
error_max = errors.max()

normalized_error = (errors - error_min) / (error_max - error_min)

health_index = 1 - normalized_error

# ======================================
# Save Health Index
# ======================================

results = pd.DataFrame({
    "window_index": np.arange(len(health_index)),
    "cycle": cycle_number,
    "reconstruction_error": errors,
    "health_index": health_index
})

results.to_csv(f"health_index_cycle_{cycle_number}.csv", index=False)

print("Health Index saved.")

# ======================================
# Plot Health Index
# ======================================

plt.figure(figsize=(10,5))
plt.plot(health_index)
plt.title("Health Index Degradation Curve")
plt.xlabel("Time Window")
plt.ylabel("Health Index")
plt.grid(True)
plt.show()

# ======================================
# Compute Degradation Slope
# ======================================

x = np.arange(len(health_index))

slope, intercept = np.polyfit(x, health_index, 1)

print("Degradation slope:", slope)

# ======================================
# Predict Failure Time
# ======================================

failure_threshold = 0.1

predicted_failure = (failure_threshold - intercept) / slope
predicted_failure = int(predicted_failure)

current_time = len(health_index)

rul = predicted_failure - current_time

print("Predicted Failure Window:", predicted_failure)
print("Current Window:", current_time)
print("Estimated RUL:", rul)

# ======================================
# Plot RUL Prediction
# ======================================

plt.figure(figsize=(10,5))

plt.plot(health_index,label="Health Index")

plt.axhline(y=failure_threshold,color='r',linestyle='--',label="Failure Threshold")

plt.axvline(x=predicted_failure,color='black',linestyle='--',label="Predicted Failure")

plt.legend()

plt.title("Health Index with RUL Prediction")

plt.xlabel("Time Window")

plt.ylabel("Health Index")

plt.grid(True)

plt.show()