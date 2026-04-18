import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load windowed data
X = pd.read_csv("X_windows_2.csv").values

# Step 1: Reconstruction error
error = np.mean(X, axis=1)

# Step 2: Threshold
threshold = np.mean(error) + 2*np.std(error)

# Step 3: Anomaly flag
anomaly_flag = (error > threshold).astype(int)

# 🔥 Step 4: FORCE FIXED NUMBER OF POINTS (like 24 hours)
num_points = 24
bins = np.array_split(anomaly_flag, num_points)

anomaly_counts = [np.sum(b) for b in bins]

# X-axis like hours
time_steps = np.arange(num_points)

# 🔥 Step 5: PLOT (MATCH STYLE EXACTLY)
plt.figure(figsize=(10,5))

plt.plot(
    time_steps,
    anomaly_counts,
    marker='o',
    linewidth=2
)

plt.title("Anomalies Over Time")
plt.xlabel("Time (Aggregated Windows)")
plt.ylabel("Number of Anomalies")
plt.grid()

plt.show()