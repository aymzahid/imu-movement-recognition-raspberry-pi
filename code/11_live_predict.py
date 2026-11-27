from sense_hat import SenseHat
from collections import deque
from importlib import import_module

import time
import numpy as np
import joblib

extract_features = import_module(
    "06_features"
).extract_features

# Load trained classifier and configuration
saved = joblib.load("results/model.joblib")

model = saved["model"]
RATE = saved["rate"]
WINDOW = saved["window"]
STEP = saved["step"]

# Initialise sensor
sense = SenseHat()

# Store only the latest 45 samples
buffer = deque(maxlen=WINDOW)

sample_count = 0

print("Live movement recognition")
print("Sampling rate:", RATE, "Hz")
print("Window size:", WINDOW)
print("Stride:", STEP)
print("Press Ctrl+C to stop.")
print("\nKeep the Pi stationary initially.")

time.sleep(2)

start = time.perf_counter()

try:

    while True:

        # Maintain sampling rate
        remaining = (
            start + sample_count / RATE
            - time.perf_counter()
        )

        if remaining > 0:
            time.sleep(remaining)

        # Read sensor measurements
        a = sense.get_accelerometer_raw()
        g = sense.get_gyroscope_raw()

        sample = [
            a["x"], a["y"], a["z"],
            g["x"], g["y"], g["z"]
        ]

        buffer.append(sample)

        sample_count += 1

        # Wait until the first window is full
        if len(buffer) < WINDOW:
            continue

        # Predict every STEP new samples
        if (sample_count - WINDOW) % STEP != 0:
            continue

        # Convert window into feature vector
        window = np.array(buffer)

        features = extract_features(window)

        features = features.reshape(1, -1)

        # Classify current movement
        probabilities = model.predict_proba(
            features
        )[0]

        best = np.argmax(probabilities)

        prediction = model.classes_[best]

        confidence = probabilities[best]

        elapsed = time.perf_counter() - start

        # Display prediction
        print(
            f"{elapsed:6.1f}s | "
            f"{prediction:12s} | "
            f"Confidence: {confidence:.1%}",
            flush=True
        )

except KeyboardInterrupt:

    print("\nLive recognition stopped.")
