import subprocess
import sys
from pathlib import Path

classes = [
    "raise",
    "rotate_cw",
    "translate",
    "rotate_ccw",
    "lower",
    "idle"
]

split = input("Dataset (train/test): ").strip()

if split not in ["train", "test", "robustness"]:
    raise ValueError("Invalid dataset")

n_trials = 8 if split == "train" else 4
total = len(classes) * n_trials
completed = 0

for label in classes:

    print("\n" + "=" * 40)
    print("MOVEMENT:", label.upper())
    print("=" * 40)

    for trial in range(1, n_trials + 1):

        path = Path("data") / label / split
        path = path / f"trial_{trial}.csv"

        if path.exists():
            completed += 1
            print("Already recorded:", path)
            continue

        print(f"\nTrial {trial}/{n_trials}")
        print(f"Overall progress: {completed}/{total}")

        input("Press ENTER when ready...")

        subprocess.run(
            [sys.executable, "code/02_record.py"],
            input=f"{label}\n{split}\n{trial}\n",
            text=True,
            check=True
        )

        completed += 1

print(f"\nCompleted: {completed}/{total}")
