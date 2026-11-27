from importlib import import_module

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

load_dataset = import_module("07_dataset").load_dataset

# 1. Selected window configuration
WINDOW_SECONDS = 3

# 2. Load training dataset
X_train, y_train, groups_train = load_dataset(
    "train", WINDOW_SECONDS
)

print("Training feature matrix:", X_train.shape)
print("Independent training trials:", len(set(groups_train)))

# 3. Create and train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 4. Calculate training accuracy
train_predictions = model.predict(X_train)

train_accuracy = accuracy_score(
    y_train, train_predictions
)

print("Training accuracy:",
      round(train_accuracy * 100, 2), "%")

# 5. Save trained model and configuration
joblib.dump({
    "model": model,
    "rate": 15,
    "window": 45,
    "step": 22,
    "channels": ["ax", "ay", "az", "gx", "gy", "gz"]
}, "results/model.joblib")

print("Model trained and saved.")

results = [{
    "Dataset": "train",
    "Trials": len(set(groups_train)),
    "Windows": len(X_train),
    "Accuracy (%)": train_accuracy * 100,
    "Macro F1 (%)": f1_score(
        y_train, train_predictions, average="macro"
    ) * 100
}]

# 6. Evaluate independent datasets
for split in ["test", "robustness"]:

    X, y, groups = load_dataset(
        split, WINDOW_SECONDS
    )

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)

    macro_f1 = f1_score(
        y, predictions, average="macro"
    )

    print("\n" + "=" * 40)
    print("Dataset:", split)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Macro F1:", round(macro_f1 * 100, 2), "%")

    print(classification_report(
        y, predictions, zero_division=0
    ))

    # 7. Calculate confusion matrix
    labels = model.classes_

    cm = confusion_matrix(
        y, predictions, labels=labels
    )

    print("Class order:", labels)
    print("Confusion matrix:")
    print(cm)

    # 8. Save individual predictions
    pd.DataFrame({
        "trial": groups,
        "actual": y,
        "predicted": predictions,
        "correct": y == predictions
    }).to_csv(
        f"results/{split}_predictions.csv",
        index=False
    )

    # 9. Save confusion matrix figure
    fig, ax = plt.subplots(figsize=(8, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    ax.set_title(
        f"{split.capitalize()} - "
        f"Accuracy: {accuracy:.2%}"
    )

    fig.tight_layout()

    fig.savefig(
        f"results/{split}_confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)

    # 10. Store evaluation results
    results.append({
        "Dataset": split,
        "Trials": len(set(groups)),
        "Windows": len(X),
        "Accuracy (%)": accuracy * 100,
        "Macro F1 (%)": macro_f1 * 100
    })

# 11. Save final evaluation summary
summary = pd.DataFrame(results)

summary.to_csv(
    "results/final_evaluation.csv",
    index=False
)

print("\nFinal evaluation summary:")
print(summary.round(2).to_string(index=False))

print("\nEvaluation complete.")
