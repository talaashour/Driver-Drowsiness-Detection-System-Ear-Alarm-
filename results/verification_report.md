# Verification Test Report - EAR Drowsiness Detection System

*EAR threshold under test: **0.219** - alarm after **30 consecutive closed frames** (1.0 s at 30 FPS).*

## Level 1 - Dataset test (frame level)

Rule: a face image is classified *Drowsy* if its EAR is below the threshold. Measured on the DDD **test split** (30%), which was not used to choose the threshold.

| Metric | Value |
|---|---|
| Test images | 12474 |
| Face/landmarks detected | 100.0% |
| ROC AUC | 0.724 |
| Accuracy | 67.4% |
| Recall (drowsy caught) | 47.5% |
| Precision | 84.8% |
| Specificity | 90.2% |
| F1 score | 0.609 |

![confusion matrix](confusion_matrix.png) ![roc](roc_curve.png)

![histogram](ear_histogram.png)

**Note:** DDD labels describe the driver's overall state, not only the eyes. Some *Drowsy* images show yawning or a tilted head with open eyes, and a single image carries no duration information. Frame-level errors here are therefore expected; the temporal counter (Levels 2-3) is what decides the alarm.

## Level 2 - Timing-logic test (simulation)

Simulated 30 FPS EAR sequences built from real dataset values (5798 open-eye samples, 3336 closed-eye samples), with 5% landmark glitches inserted inside closures.

| Test | Trials | Expected | Result |
|---|---|---|---|
| A. Drowsy episode (1.5-4 s closure) | 300 | alarm every time | **299/300 detected, 1 missed** |
| B. Normal driving with blinks (30 s each) | 300 | no alarm | **0 false alarms** in 150 min; 4610 blinks counted |
| C. Boundary: 0.5 s closure | 100 | no alarm | 0/100 alarms |
| C. Boundary: 0.8 s closure | 100 | no alarm | 1/100 alarms |
| C. Boundary: 1.2 s closure | 100 | alarm | 100/100 alarms |
| C. Boundary: 1.5 s closure | 100 | alarm | 99/100 alarms |

Detection latency after eyes close: mean **1.03 s**, max **1.83 s** (design target: 1.0 s).

![simulation](simulation_example.png)

## Level 3 - Live webcam test (end to end)

**Protocol:** run `python main.py`. For each trial press **m**, then close your eyes for about 2 seconds, then open them. Between trials, drive/look normally and blink naturally. Repeat under several conditions (normal light, dim light, with glasses, head slightly turned). An alarm must follow every marker within 6 s.

| Session | Threshold | FPS | Duration | Trials | Detected | Missed | Unmarked alarms | Blinks | Mean latency |
|---|---|---|---|---|---|---|---|---|---|
| session_20261203_181709.csv | 0.2000 | 10.22 | 76 s | 10 | 10 | 0 | 0 | 29 | 1.34 s |
| session_20261203_182424.csv | 0.2125 | 12.97 | 82 s | 10 | 10 | 0 | 0 | 30 | 1.26 s |
| session_20261203_182653.csv | 0.2361 | 10.12 | 85 s | 10 | 10 | 0 | 0 | 6 | 1.59 s |
| session_20261203_183005.csv | 0.2015 | 9.66 | 93 s | 10 | 10 | 0 | 0 | 7 | 1.58 s |

**Total: 40/40 drowsy trials detected, 0 missed, 0 unmarked alarms.**

*Latency is measured from the key press, so it includes the moment it takes the tester to close their eyes after pressing 'm'.* *Unmarked alarms are alarms with no marker before them - check whether they were real (e.g. you closed your eyes without pressing m) or false.*

## Conclusion

Requirement *zero missed drowsy events*: simulation: 1 missed drowsy events, 0 false alarms on blinks; live test: 0 missed of 40 trials.
