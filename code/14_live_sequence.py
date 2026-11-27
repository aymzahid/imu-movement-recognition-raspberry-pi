from sense_hat import SenseHat
from collections import deque
from importlib import import_module

import time
import numpy as np
import joblib
import csv

# Load feature extraction and trained model

extract_features = import_module(
    "06_features"
).extract_features

saved = joblib.load("results/model.joblib")

model = saved["model"]
RATE = saved["rate"]
WINDOW = saved["window"]

assert model.n_features_in_ == 30

# Motion detection configuration

MOTION_WINDOW = RATE

ACC_THRESHOLD = 0.022
GYRO_THRESHOLD = 0.060

PRE_SAMPLES = 5
QUIET_SAMPLES = RATE

# Required movement sequence

SEQUENCE = [
    "raise",
    "lower",
    "rotate_cw",
    "translate",
    "rotate_ccw"
]

sense = SenseHat()

motion_buffer = deque(maxlen=MOTION_WINDOW)
history = deque(maxlen=MOTION_WINDOW + PRE_SAMPLES)

event_buffer = []

recording = False
armed = False

quiet_count = 0
state = 0
completed = 0
sample_count = 0

# Motion activity calculation

def motion_activity(window):

    acc = window[:, :3]
    gyro = window[:, 3:]

    dynamic_acc = acc - np.mean(acc, axis=0)

    acc_activity = np.sqrt(
        np.mean(np.sum(dynamic_acc ** 2, axis=1))
    )

    gyro_activity = np.sqrt(
        np.mean(np.sum(gyro ** 2, axis=1))
    )

    return acc_activity, gyro_activity


print("LIVE MOVEMENT SEQUENCE")
print("Sequence:", " -> ".join(SEQUENCE))
print("Sampling rate:", RATE)
print("Classification window:", WINDOW)
print("Keep stationary before each movement.")
print("Press Ctrl+C to stop.")

time.sleep(2)

start = time.perf_counter()

with open(
    "results/live_sequence_log.csv",
    "a",
    newline=""
) as logfile:

    writer = csv.writer(logfile)

    if logfile.tell() == 0:
        writer.writerow([
            "Time",
            "Prediction",
            "Confidence",
            "Expected",
            "State",
            "Completed"
        ])

    try:

        while True:

            remaining = (
                start + sample_count / RATE
                - time.perf_counter()
            )

            if remaining > 0:
                time.sleep(remaining)

            a = sense.get_accelerometer_raw()
            g = sense.get_gyroscope_raw()

            sample = [
                a["x"], a["y"], a["z"],
                g["x"], g["y"], g["z"]
            ]

            sample_count += 1

            motion_buffer.append(sample)
            history.append(sample)

            if len(motion_buffer) < MOTION_WINDOW:
                continue

            acc_activity, gyro_activity = (
                motion_activity(
                    np.array(motion_buffer)
                )
            )

            moving = (
                acc_activity > ACC_THRESHOLD
                or gyro_activity > GYRO_THRESHOLD
            )

            # Wait for a stationary period

            if not moving:
                quiet_count += 1
            else:
                quiet_count = 0

            if not recording and not armed:

                if quiet_count >= QUIET_SAMPLES:
                    armed = True

                    print(
                        "\nREADY | Expected:",
                        SEQUENCE[state],
                        flush=True
                    )

            # Detect movement onset

            if armed and moving and not recording:

                recording = True
                armed = False

                event_buffer = list(history)

                print(
                    "Motion detected",
                    flush=True
                )

            elif recording:

                event_buffer.append(sample)

            # Classify one complete window

            if recording and len(event_buffer) >= WINDOW:

                window = np.array(
                    event_buffer[:WINDOW]
                )

                features = extract_features(
                    window
                ).reshape(1, -1)

                probabilities = model.predict_proba(
                    features
                )[0]

                best = np.argmax(probabilities)

                prediction = model.classes_[best]
                confidence = probabilities[best]

                expected = SEQUENCE[state]

                print(
                    f"Detected: {prediction} | "
                    f"Confidence: {confidence:.1%} | "
                    f"Expected: {expected}",
                    flush=True
                )

                # State machine

                if prediction == "idle":

                    print("Idle ignored")

                elif prediction == expected:

                    state += 1

                    print(
                        f"CORRECT: "
                        f"{state}/{len(SEQUENCE)}"
                    )

                    if state == len(SEQUENCE):

                        completed += 1

                        print(
                            "\nSEQUENCE COMPLETED!"
                        )

                        print(
                            "Successful sequences:",
                            completed
                        )

                        state = 0

                else:

                    print("WRONG ORDER - RESET")

                    # Allow a new sequence to start
                    # if Raise was recognised

                    state = (
                        1 if prediction == SEQUENCE[0]
                        else 0
                    )

                writer.writerow([
                    round(
                        time.perf_counter() - start,
                        3
                    ),
                    prediction,
                    round(float(confidence), 4),
                    expected,
                    state,
                    completed
                ])

                logfile.flush()

                recording = False
                event_buffer = []
                quiet_count = 0

    except KeyboardInterrupt:

        print("\nRecognition stopped.")

        print(
            "Completed sequences:",
            completed
        )
