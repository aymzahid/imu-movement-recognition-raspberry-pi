from sense_hat import SenseHat
import time
import csv
from pathlib import Path
import numpy as np

sense = SenseHat()

RATE = 15
DURATION = 5
N = RATE * DURATION

classes = [
    "raise",
    "rotate_cw",
    "translate",
    "rotate_ccw",
    "lower",
    "idle"
]

label = input("Movement label: ").strip()

if label not in classes:
    raise ValueError("Invalid movement label")

split = input("Dataset (pilot/train/test): ").strip()

if split not in ["pilot", "train", "test", "robustness"]:
    raise ValueError("Invalid dataset")

trial = int(input("Trial number: "))

folder = Path("data") / label / split
folder.mkdir(parents=True, exist_ok=True)

path = folder / f"trial_{trial}.csv"

if path.exists():
    raise FileExistsError(path)

print("Get ready...")
time.sleep(2)
print("START")

rows = []
start = time.perf_counter()

for i in range(N):
    remaining = start + i / RATE - time.perf_counter()

    if remaining > 0:
        time.sleep(remaining)

    t = time.perf_counter() - start

    a = sense.get_accelerometer_raw()
    g = sense.get_gyroscope_raw()

    rows.append([
        t,
        a["x"], a["y"], a["z"],
        g["x"], g["y"], g["z"],
        label, trial
    ])

print("STOP")

with open(path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "time", "ax", "ay", "az",
        "gx", "gy", "gz",
        "label", "trial"
    ])

    writer.writerows(rows)

dt = np.diff([r[0] for r in rows])

print("Saved:", path)
print("Samples:", len(rows))
print("Actual Hz:", round(1 / np.mean(dt), 2))
print("Interval std (ms):",
      round(np.std(dt) * 1000, 2))
