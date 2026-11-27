import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

classes = [
    "raise", "rotate_cw", "translate",
    "rotate_ccw", "lower", "idle"
]

fig, axes = plt.subplots(6, 2, figsize=(14, 18))

for i, label in enumerate(classes):

    path = Path("data") / label / "pilot/trial_1.csv"
    df = pd.read_csv(path)

    for channel in ["ax", "ay", "az"]:
        axes[i, 0].plot(
            df["time"], df[channel], label=channel
        )

    for channel in ["gx", "gy", "gz"]:
        axes[i, 1].plot(
            df["time"], df[channel], label=channel
        )

    axes[i, 0].set_title(label + " - Accelerometer")
    axes[i, 1].set_title(label + " - Gyroscope")

    axes[i, 0].set_ylabel("Acceleration (g)")
    axes[i, 1].set_ylabel("Angular velocity (rad/s)")

    for ax in axes[i]:
        ax.set_xlabel("Time (s)")
        ax.set_xlim(0, 5)
        ax.legend()
        ax.grid(alpha=0.3)

    axes[i, 0].set_ylim(-1.5, 1.5)
    axes[i, 1].set_ylim(-2, 2)

plt.tight_layout()
plt.savefig("results/pilot_comparison.png", dpi=150)
plt.close()

print("Saved: results/pilot_comparison.png")
