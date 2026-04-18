import pandas as pd
import numpy as np

df = pd.read_csv(r"C:\Users\pavit\programing\Machinery_anomaly_detection\data\processed\excavator_cycle_5_cleaned.csv")
feature_cols = [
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

X_raw = df[feature_cols].values
# print(np.max(X_raw))
# print(np.min(X_raw))

# print(df[feature_cols].isna().sum())
# print(df[df[feature_cols].isna().any(axis=1)].head())

def create_sliding_windows(data, window_size, stride):
    windows = []
    for start in range(0, len(data) - window_size + 1, stride):
        end = start + window_size
        windows.append(data[start:end])
    return np.array(windows)

WINDOW_SIZE = 20   # 60 seconds
STRIDE = 1         # every 3 seconds

X_windows = create_sliding_windows(
    X_raw,
    window_size=WINDOW_SIZE,
    stride=STRIDE
)

import numpy as np

np.save("excavator_cycle_5.npy", X_windows)

import pandas as pd

num_windows, window_size, num_features = X_windows.shape

# Flatten each window into one row
X_flat = X_windows.reshape(num_windows, window_size * num_features)

df_windows = pd.DataFrame(X_flat)
# df_windows.to_csv("excavator_cycle_1.csv", index=False)

print("Sliding window data saved as CSV!")



