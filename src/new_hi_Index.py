import numpy as np
import torch
import matplotlib.pyplot as plt
from models.lstm_autoencoder import LSTMAutoencoder

# ==============================
# DATASET PATHS
# ==============================

datasets = [
r"C:\Users\pavit\programing\Machinery_anomaly_detection\excavator_cycle_1.npy",
r"C:\Users\pavit\programing\Machinery_anomaly_detection\excavator_cycle_2.npy",
r"C:\Users\pavit\programing\Machinery_anomaly_detection\excavator_cycle_3.npy",
r"C:\Users\pavit\programing\Machinery_anomaly_detection\excavator_cycle_4.npy",
r"C:\Users\pavit\programing\Machinery_anomaly_detection\excavator_cycle_5.npy"
]

# ==============================
# LOAD MODEL
# ==============================

sensor_count = 9

model = LSTMAutoencoder(
    n_features=sensor_count,
    hidden_size=64
)

model.load_state_dict(torch.load(r"C:\Users\pavit\programing\Machinery_anomaly_detection\src\models\lstm_autoencoder.pth"))
model.eval()

# ==============================
# LOAD ALL DATASETS
# ==============================

all_windows = []

for file in datasets:

    data = np.load(file)

    print(file, data.shape)

    all_windows.append(data)

X_windows = np.concatenate(all_windows, axis=0)

print("Total windows:", X_windows.shape)

X_tensor = torch.tensor(X_windows, dtype=torch.float32)

# ==============================
# RUN MODEL
# ==============================

with torch.no_grad():

    recon = model(X_tensor)

errors = ((X_tensor - recon)**2).mean(dim=(1,2)).cpu().numpy()

# ==============================
# HEALTH INDEX
# ==============================

error_min = errors.min()
error_max = errors.max()

normalized_error = (errors - error_min)/(error_max - error_min)

health_index = 1 - normalized_error

# ==============================
# PLOT HI CURVE
# ==============================

plt.figure(figsize=(12,5))

plt.plot(health_index)

plt.title("Full Degradation Health Index")

plt.xlabel("Time Window")

plt.ylabel("Health Index")

plt.grid()

plt.show()

# ==============================
# COMPUTE SLOPE
# ==============================

x = np.arange(len(health_index))

slope, intercept = np.polyfit(x, health_index, 1)

print("Degradation slope:", slope)

# ==============================
# FAILURE PREDICTION
# ==============================

failure_threshold = 0.1

predicted_failure = (failure_threshold - intercept)/slope

predicted_failure = int(predicted_failure)

current_time = len(health_index)

RUL = predicted_failure - current_time

print("Predicted Failure Window:", predicted_failure)

print("Current Window:", current_time)

print("Estimated RUL:", RUL)

# ==============================
# RUL CURVE
# ==============================

rul_curve = predicted_failure - x

plt.figure(figsize=(12,5))

plt.plot(rul_curve)

plt.title("Remaining Useful Life Curve")

plt.xlabel("Time Window")

plt.ylabel("RUL")

plt.grid()

plt.show()

# ==============================
# HI + FAILURE POINT
# ==============================

plt.figure(figsize=(12,5))

plt.plot(health_index,label="Health Index")

plt.axhline(y=failure_threshold,color='r',linestyle='--',label="Failure Threshold")

plt.axvline(x=predicted_failure,color='black',linestyle='--',label="Predicted Failure")

plt.legend()

plt.title("HI with Predicted Failure")

plt.xlabel("Time Window")

plt.ylabel("Health Index")

plt.grid()

plt.show()