import pandas as pd
import numpy as np

df = pd.read_csv(r"C:\Users\pavit\programing\Machinery_anomaly_detection\data\raw\excavator_cycle_5.csv")

# df.loc[df["pump_pressure"] < 0, "pump_pressure"] = 0
# df.loc[df["cylinder_pressure"] < 0, "cylinder_pressure"] = 0
# df.loc[df["load"] < 0, "load"] = 0

# df["pump_pressure"] = df["pump_pressure"].rolling(5, min_periods=1).mean()
# df["cylinder_pressure"] = df["cylinder_pressure"].rolling(5, min_periods=1).mean()
# df["vibration_rms"] = df["vibration_rms"].rolling(10, min_periods=1).mean()


from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
features = df.columns.difference(["time_sec", "time_hms" , "is_anomaly"])
df[features] = scaler.fit_transform(df[features])

df.to_csv(r"C:\Users\pavit\programing\Machinery_anomaly_detection\data\processed\excavator_cycle_5_cleaned.csv", index=False)

# from sklearn.preprocessing import StandardScaler

# scaler = StandardScaler()
# df_ml = df.copy()

# features = df_ml.columns.difference(["time_sec", "time_hms"])
# df_ml[features] = scaler.fit_transform(df_ml[features])

# df_ml.to_csv(r"C:\Users\pavit\programing\Machinery_anomaly_detection\data\processed\excavator_ml_ready.csv", index=False)


