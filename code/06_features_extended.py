import numpy as np
import pandas as pd

# Configuration
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]

RATE = 15
WINDOW_SECONDS = 3
WINDOW = RATE * WINDOW_SECONDS
OVERLAP = 0.5
STEP = round(WINDOW * (1 - OVERLAP))


def extract_features(window):

    features = []

    # 1. Original statistical features
    # Five features for each of the six channels

    for channel in range(6):

        x = window[:, channel]

        features.extend([
            np.mean(x),
            np.std(x),
            np.min(x),
            np.max(x),
            np.sqrt(np.mean(x ** 2))
        ])

    # 2. Separate accelerometer and gyroscope

    acc = window[:, :3]
    gyro = window[:, 3:]

    # 3. Calculate vector magnitudes

    acc_mag = np.linalg.norm(acc, axis=1)
    gyro_mag = np.linalg.norm(gyro, axis=1)

    # 4. Calculate acceleration variation

    dynamic_acc = acc - np.mean(acc, axis=0)

    dynamic_rms = np.sqrt(
        np.mean(np.sum(dynamic_acc ** 2, axis=1))
    )

    # 5. Additional combined-axis features

    features.extend([
        np.std(acc_mag),
        np.ptp(acc_mag),
        dynamic_rms,
        np.mean(gyro_mag),
        np.max(gyro_mag),
        np.std(gyro_mag)
    ])

    return np.array(features)


def make_windows(data, window=WINDOW, step=STEP):

    windows = []

    for start in range(
        0, len(data) - window + 1, step
    ):

        windows.append(
            data[start:start + window]
        )

    return windows


# Test feature extraction on one recording

if __name__ == "__main__":

    df = pd.read_csv(
        "data/raise/train/trial_1.csv"
    )

    data = df[CHANNELS].to_numpy()

    windows = make_windows(data)

    print("Original shape:", data.shape)
    print("Window size:", WINDOW)
    print("Stride:", STEP)
    print("Number of windows:", len(windows))

    for i, window in enumerate(windows):

        features = extract_features(window)

        print(f"\nWindow {i+1}:")
        print("Feature shape:", features.shape)

        print("Original 30 features:")
        print(features[:30].round(4))

        print("\nAdditional features:")

        names = [
            "Acceleration magnitude std",
            "Acceleration magnitude range",
            "Dynamic acceleration RMS",
            "Gyroscope magnitude mean",
            "Gyroscope magnitude max",
            "Gyroscope magnitude std"
        ]

        for name, value in zip(names, features[30:]):

            print(f"{name}: {value:.4f}")
