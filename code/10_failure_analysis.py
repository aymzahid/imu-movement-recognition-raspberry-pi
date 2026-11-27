import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

cases = [
    ("idle", "test", 1, "Lower"),
    ("raise", "test", 3, "Idle"),
    ("lower", "robustness", 4, "Translate")
]

fig, axes = plt.subplots(
    3, 2, figsize=(12, 10),
    sharex=True
)

for i, (label, split, trial, predicted) in enumerate(cases):

    path = f"data/{label}/{split}/trial_{trial}.csv"

    df = pd.read_csv(path)

    t = df["time"]

    for channel in ["ax", "ay", "az"]:
        axes[i, 0].plot(t, df[channel], label=channel)

    for channel in ["gx", "gy", "gz"]:
        axes[i, 1].plot(t, df[channel], label=channel)

    axes[i, 0].set_title(
        f"{label} -> {predicted} | Accelerometer"
    )

    axes[i, 1].set_title(
        f"{label} -> {predicted} | Gyroscope"
    )

    axes[i, 0].set_ylabel("Acceleration (g)")
    axes[i, 1].set_ylabel("Angular velocity (rad/s)")

    axes[i, 0].set_ylim(-1.5, 1.5)
    axes[i, 1].set_ylim(-2, 2)

    for ax in axes[i]:
        ax.axvspan(0, 3, color="blue", alpha=0.07)
        ax.axvspan(22/15, 67/15,
                   color="orange", alpha=0.07)

        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_xlabel("Time (s)")

fig.tight_layout()

fig.savefig(
    "results/failure_analysis.png",
    dpi=200
)

print("Saved results/failure_analysis.png")
