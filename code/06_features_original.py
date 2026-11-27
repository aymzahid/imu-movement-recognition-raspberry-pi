import numpy as np
import pandas as pd

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]

RATE = 15
WINDOW_SECONDS = 3
WINDOW = RATE * WINDOW_SECONDS
OVERLAP = 0.5
STEP = round(WINDOW * (1 - OVERLAP))


def extract_features(window):
    features = []

    for channel in range(6):
        x = window[:, channel]

        features.extend([
            np.mean(x),
            np.std(x),
            np.min(x),
            np.max(x),
            np.sqrt(np.mean(x ** 2))
        ])

    return np.array(features)


def make_windows(data, window=WINDOW, step=STEP):
    windows = []

    for start in range(0, len(data) - window + 1, step):
        windows.append(data[start:start + window])

    return windows


if __name__ == "__main__":

    df = pd.read_csv("data/raise/train/trial_1.csv")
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
        print("Features:", features.round(4))

