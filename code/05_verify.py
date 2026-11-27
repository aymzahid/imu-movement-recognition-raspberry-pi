from pathlib import Path
import pandas as pd
import numpy as np

classes = [
    "raise", "rotate_cw", "translate",
    "rotate_ccw", "lower", "idle"
]

splits = {
    "train": 8,
    "test": 4,
    "robustness": 4
}

channels = ["ax", "ay", "az", "gx", "gy", "gz"]
rows = []
errors = []

for label in classes:
    for split, expected in splits.items():

        files = list(
            (Path("data") / label / split).glob("*.csv")
        )

        if len(files) != expected:
            errors.append(f"{label}/{split}: wrong trial count")

        rates = []
        jitters = []
        samples = 0

        for file in files:
            df = pd.read_csv(file)
            samples += len(df)

            if len(df) != 75:
                errors.append(f"{file}: wrong sample count")

            if not np.isfinite(df[channels].to_numpy()).all():
                errors.append(f"{file}: invalid sensor values")

            if not (df["label"] == label).all():
                errors.append(f"{file}: wrong label")

            dt = np.diff(df["time"])

            if len(dt) == 0 or not np.isfinite(dt).all() or np.any(dt <= 0):
                errors.append(f"{file}: invalid timestamps")
                continue

            rates.append(1 / np.mean(dt))
            jitters.append(np.std(dt) * 1000)

        rows.append({
            "Movement": label,
            "Dataset": split,
            "Trials": len(files),
            "Samples": samples,
            "Mean Hz": np.mean(rates) if rates else np.nan,
            "Jitter ms": np.mean(jitters) if jitters else np.nan
        })

summary = pd.DataFrame(rows)

print(summary.round(2).to_string(index=False))
print("\nTotal trials:", summary["Trials"].sum())
print("Total samples:", summary["Samples"].sum())

print("\nErrors:", len(errors))
for error in errors:
    print(error)

summary.to_csv(
    "results/dataset_verification.csv", index=False
)

