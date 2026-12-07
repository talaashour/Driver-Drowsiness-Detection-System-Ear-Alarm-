# Driver Drowsiness Detection System (EAR + Alarm)

A real-time driver monitor. The webcam tracks the eyes, the program computes the
**Eye Aspect Ratio (EAR)**, and if the eyes stay closed for **1 second** an
**alarm** goes off. Normal blinks are counted but never trigger the alarm.

## Requirements
- Windows 10/11 with a webcam
- Python 3.12 or newer
- Internet the first time (to install libraries and download the face model)

## Setup (once)

Open the folder that contains `main.py` in VS Code, open a terminal
(**Terminal → New Terminal**) and run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q
```

The last command should print `8 passed`. In every new terminal, activate the
environment again with `.\venv\Scripts\Activate.ps1` (you should see `(venv)`).

## Run

```powershell
python main.py
```

1. Keep your eyes open for the 5-second calibration.
2. Blink normally: the blink counter goes up, no alarm.
3. Close your eyes for 2 seconds: the alarm sounds and a red banner appears.
4. Press **q** to quit (**m** marks a test trial, **s** turns the sound on/off).

## Reproduce the results

Download the [Driver Drowsiness Dataset (DDD)](https://www.kaggle.com/datasets/ismailnasri20/driver-drowsiness-dataset-ddd),
unzip it, and use the folder that contains `Drowsy` and `Non Drowsy` as `--data`:

```powershell
python extract_ear.py --data "PATH\TO\Driver Drowsiness Dataset (DDD)"   # EAR of every image (~15 min)
python tune_threshold.py                                                 # threshold + ROC and histogram
python verify.py                                                         # verification report
python examples.py --data "PATH\TO\Driver Drowsiness Dataset (DDD)"      # example images + threshold chart
```

All outputs are saved in `results/`. `verify.py` also reads the live-test logs
(`results/session_*.csv`) that `main.py` writes.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named cv2` / `mediapipe` | Activate the environment, then run from the terminal with `python main.py` |
| *running scripts is disabled* | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `Could not open video source '0'` | Close other apps using the camera |

## Project files

| File | Purpose |
|---|---|
| `main.py` | Live webcam detector with alarm |
| `extract_ear.py` | EAR of every dataset image |
| `tune_threshold.py` | Chooses the EAR threshold |
| `verify.py` | Verification report |
| `examples.py` | Example images and threshold chart |
| `src/ear.py` | EAR formula and eye landmarks |
| `src/landmarks.py` | MediaPipe face landmarks |
| `src/detector.py` | Blink / drowsiness counter |
| `src/alarm.py` | Alarm sound |
| `src/data_utils.py` | Train/test split and metrics |
| `tests/test_logic.py` | Unit tests |
