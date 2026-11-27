from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

load_dataset = import_module("07_dataset").load_dataset

# Load extended features
X, y, groups = load_dataset("train", 3)

# Same grouped folds as before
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

results = []

# Compare original and extended features
for n_features in [30, 36]:

    X_selected = X[:, :n_features]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    predictions = cross_val_predict(
        model,
        X_selected,
        y,
        cv=folds
    )

    print("\n" + "=" * 40)
    print("Number of features:", n_features)

    print(classification_report(
        y, predictions, zero_division=0
    ))

    labels = np.unique(y)

    print("Class order:", labels)

    print("Confusion matrix:")
    print(confusion_matrix(
        y, predictions, labels=labels
    ))

    report = classification_report(
        y,
        predictions,
        output_dict=True,
        zero_division=0
    )

    for label in labels:

        results.append({
            "Features": n_features,
            "Movement": label,
            "Precision": report[label]["precision"],
            "Recall": report[label]["recall"],
            "F1": report[label]["f1-score"]
        })

pd.DataFrame(results).to_csv(
    "results/feature_comparison_per_class.csv",
    index=False
)
