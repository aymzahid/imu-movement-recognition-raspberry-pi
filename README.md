# IMU Movement Recognition (Raspberry Pi + Sense HAT)

Recognises hand movements from the accelerometer and gyroscope of a Raspberry Pi Sense HAT held in the hand. A state machine on top of the classifier checks **live, on the Pi**, whether the movements came in the right order.

Assignment 2 of *Pervasive Computing: Design and Development* (JKU Linz, 2026W).
Team: Zahid Khan, Dara Forouzen.

## Movements

| Class | Movement |
|---|---|
| `raise` | bend the elbow and lift the forearm |
| `lower` | lower the forearm again |
| `rotate_cw` | twist the forearm clockwise |
| `rotate_ccw` | twist the forearm counter-clockwise |
| `translate` | slide the forearm sideways without turning |
| `idle` | hand still (background class) |

**Sequence to detect:** `raise → lower → rotate_cw → translate → rotate_ccw`

## Results

| | |
|---|---|
| Sampling | 15 Hz (at a nominal 50 Hz the Sense HAT delivered only 22.7 Hz, so a stable lower rate was used) |
| Windows | 3 s (45 samples), step 22 samples (≈ 50 % overlap) |
| Features | 30: mean, std, min, max and RMS of each of the 6 channels (ax, ay, az, gx, gy, gz) |
| Classifier | Random Forest, 100 trees (compared with k-NN, k = 3) |
| Data | per class 8 training + 4 test trials + 4 second-person trials, 5 s each (96 trials) |
| **Test accuracy** | **93.75 %** (45/48 windows), macro F1 93.7 % |
| Second person | 97.92 % (47/48 windows) |

- Window length was chosen by grouped 4-fold validation: 2 s gave 95.8 %, **3 s gave 97.9 %**, 5 s gave 95.8 % (Random Forest).
- Test trials were recorded separately and never used for training. Windows of one trial never land in both training and validation.
- Errors: 2 idle windows were predicted as `lower` (the idle recording contained movement), and 1 raise window as `idle` (the movement started late).

## Live sequence logic

The program on the Pi reads the sensor continuously and classifies a sliding window. On top of that:
- `idle` is ignored and never advances the sequence
- a repeated prediction does not count as a new movement (there must be a quiet period between movements)
- a wrong movement resets the progress
- after all five movements in order it prints **SEQUENCE COMPLETED**

## Project layout

```
code/
  01_sensor_test.py         measure the real sampling rate at 10–50 Hz          (Pi)
  02_record.py              record one labelled 5 s trial                        (Pi)
  03_pilot_analysis.py      plot the pilot trials of every class
  04_collect.py             guided collection of all trials                      (Pi)
  05_verify.py              check every trial file (count, length, rate)
  06_features.py            windowing + the 30 features (used by all later steps)
  06_features_extended.py   variant with 6 extra magnitude features (36 in total)
  06_features_original.py   copy of the original feature version
  07_dataset.py             build the feature tables for train / test / robustness
  08_compare.py             k-NN vs Random Forest, grouped CV, 2 / 3 / 5 s windows
  09_train_evaluate.py      train the final model, test + second-person evaluation, confusion matrices
  10_failure_analysis.py    plots of the misclassified windows
  11_live_predict.py        live predictions only                                (Pi)
  12_feature_comparison.py  30 vs 36 features
  13_motion_analysis.py     how much each trial actually moves
  14_live_sequence.py       live recognition + sequence state machine            (Pi)
data/<class>/<train|test|robustness>/trial_N.csv   timestamp, ax, ay, az, gx, gy, gz
pilot/                      stationary recordings at different sampling rates
results/                    tables, confusion matrices, failure plots, model.joblib
report/A2_IMU_Report.pdf
```

## Run it

Run every script **from the project folder** (not from inside `code/`), because the paths are relative to it:

```bash
pip install -r requirements.txt

# offline, on the Pi or a laptop
python code/05_verify.py
python code/08_compare.py
python code/09_train_evaluate.py      # writes results/model.joblib + confusion matrices

# on the Pi only (needs the Sense HAT)
python code/14_live_sequence.py       # Ctrl+C to stop
```

`sense-hat` is only available on the Raspberry Pi. The recording and live scripts (marked "Pi" above) need it; all the others also run on a laptop.
