from sense_hat import SenseHat
import time
import numpy as np
import pandas as pd

sense = SenseHat()
rows = []

target_rate = 15
duration = 5
interval = 1 / target_rate

print("Keep the Raspberry Pi stationary.")
time.sleep(2)

print("Recording...")
start = time.perf_counter()

while time.perf_counter() - start < duration:
    t = time.perf_counter() - start

    a = sense.get_accelerometer_raw()
    g = sense.get_gyroscope_raw()

    rows.append([
        t, a["x"], a["y"], a["z"],
        g["x"], g["y"], g["z"]
    ])

    remaining = start + len(rows) * interval - time.perf_counter()

    if remaining > 0:
        time.sleep(remaining)

df = pd.DataFrame(
    rows,
    columns=["time", "ax", "ay", "az", "gx", "gy", "gz"]
)

dt = np.diff(df["time"])

df.to_csv(
    f"pilot/stationary_{target_rate}hz.csv",
    index=False
)

print("\nSamples:", len(df))
print("Target rate:", target_rate, "Hz")
print("Actual rate:", round(1 / np.mean(dt), 2), "Hz")
print("Mean interval:", round(np.mean(dt) * 1000, 2), "ms")
print("Interval std:", round(np.std(dt) * 1000, 2), "ms")

print("\nSensor statistics:")
print(df.iloc[:, 1:].describe().round(4).to_string())
