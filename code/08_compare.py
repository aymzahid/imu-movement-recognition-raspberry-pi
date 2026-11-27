from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

load_dataset = import_module("07_dataset").load_dataset

results = []

for seconds in [2, 3, 5]:

    X, y, groups = load_dataset("train", seconds)

    # Assign complete trials to four balanced folds
    trial_numbers = np.array([
        int(Path(g).stem.split("_")[-1])
        for g in groups
    ])

    fold_ids = (trial_numbers - 1) % 4

    folds = [
        (
            np.where(fold_ids != f)[0],
            np.where(fold_ids == f)[0]
        )
        for f in range(4)
    ]

    models = {
        "kNN": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=3)
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    for name, model in models.items():

        scores = cross_validate(
            model,
            X,
            y,
            cv=folds,
            scoring=["accuracy", "f1_macro"]
        )

        results.append({
            "Window seconds": seconds,
            "Classifier": name,
            "Training windows": len(X),
            "Accuracy (%)":
                scores["test_accuracy"].mean() * 100,
            "Accuracy std (%)":
                scores["test_accuracy"].std() * 100,
            "Macro F1 (%)":
                scores["test_f1_macro"].mean() * 100
        })

df = pd.DataFrame(results)

df.to_csv(
    "results/classifier_comparison.csv",
    index=False
)

print(df.round(2).to_string(index=False))
