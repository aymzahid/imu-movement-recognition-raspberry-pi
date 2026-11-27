from pathlib import Path
import numpy as np
import pandas as pd

from importlib import import_module

feature_module = import_module("06_features")

extract_features = feature_module.extract_features
make_windows = feature_module.make_windows
CHANNELS = feature_module.CHANNELS
RATE = feature_module.RATE


def load_dataset(split, window_seconds=3):

    X = []
    y = []
    groups = []

    window = int(RATE * window_seconds)
    step = round(window * 0.5)

    for path in sorted(Path("data").glob(
            f"*/{split}/trial_*.csv")):

        df = pd.read_csv(path)

        label = path.parent.parent.name
        trial_id = str(path)

        data = df[CHANNELS].to_numpy()

        windows = make_windows(data, window, step)

        for segment in windows:

            X.append(extract_features(segment))
            y.append(label)
            groups.append(trial_id)

    return np.array(X), np.array(y), np.array(groups)


if __name__ == "__main__":

    for split in ["train", "test", "robustness"]:

        X, y, groups = load_dataset(split)

        print("\nDataset:", split)
        print("Feature matrix:", X.shape)
        print("Labels:", y.shape)
        print("Independent trials:", len(set(groups)))

        labels, counts = np.unique(y, return_counts=True)

        for label, count in zip(labels, counts):
            print(label, ":", count)
