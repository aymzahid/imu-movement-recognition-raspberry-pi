from pathlib import Path
import numpy as np
import pandas as pd

RATE = 15
WINDOW = RATE
STEP = 5

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]

results = []

for path in sorted(Path("data").glob("*/train/*.csv")):

    label = path.parent.parent.name

    df = pd.read_csv(path)
    data = df[CHANNELS].to_numpy()

    for start in range(0, len(data) - WINDOW + 1, STEP):

        window = data[start:start + WINDOW]

        acc = window[:, :3]
        gyro = window[:, 3:]

        dynamic_acc = acc - np.mean(acc, axis=0)

        acc_activity = np.sqrt(
            np.mean(np.sum(dynamic_acc ** 2, axis=1))
        )

        gyro_activity = np.sqrt(
            np.mean(np.sum(gyro ** 2, axis=1))
        )

        results.append({
            "Movement": label,
            "Trial": str(path),
            "Start": start / RATE,
            "Acceleration": acc_activity,
            "Gyroscope": gyro_activity
        })

df = pd.DataFrame(results)

df.to_csv(
    "results/motion_analysis.csv",
    index=False
)

for label, group in df.groupby("Movement"):

    print("\nMovement:", label)

    print(
        group[["Acceleration", "Gyroscope"]]
        .describe(percentiles=[0.1, 0.5, 0.9, 0.95])
        .round(4)
    )
