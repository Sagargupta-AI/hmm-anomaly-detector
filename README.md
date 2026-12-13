# HMM Machine Sensor Anomaly Detector

A runnable Python project that trains a Gaussian Hidden Markov Model (HMM) on normal simulated machine sensor readings and detects unusual patterns in a test stream.

## Requirements
- Python 3.10 or 3.11 recommended
- Windows, macOS, or Linux

## Run on Windows (PowerShell)

Open PowerShell in this project folder and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/generate_data.py
python src/train_detector.py
python src/detect_stream.py
```

If PowerShell blocks activation, run this once in that terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Project structure

```text
hmm_anomaly_detector/
├── data/
├── models/
├── outputs/
├── src/
│   ├── generate_data.py
│   ├── train_detector.py
│   └── detect_stream.py
├── requirements.txt
└── README.md
```

## How it works
1. `generate_data.py` creates normal training data and a test sensor stream with labelled abnormal intervals.
2. `train_detector.py` standardizes temperature and vibration, compares 2–5 hidden states using BIC, fits the best Gaussian HMM, and saves it.
3. The anomaly threshold is the 1st percentile of average log-likelihoods from non-overlapping normal training windows.
4. `detect_stream.py` scores each rolling window of 50 observations. A score below the threshold marks that window as anomalous.
5. It writes a CSV of scores/predictions and a plot with detected regions shaded red.

## Model selection rationale
The hidden-state count is not chosen arbitrarily. Candidate Gaussian HMMs with 2, 3, 4, and 5 states are fitted to the normal training sequence. The model with the lowest Bayesian Information Criterion (BIC) is selected. BIC balances fit quality against model complexity. In this simulated data, three operating modes were generated, but the selected count is determined by BIC when you run the experiment.

## Output files
- `outputs/detection_results.csv`
- `outputs/anomaly_detection.png`
- `models/hmm_detector.joblib`

## Notes
This is a self-contained simulated demonstration because no sensor dataset was attached to the assignment. For real deployment, replace the generated CSV files with timestamped sensor readings, calibrate the threshold on a separate normal validation set, and monitor false positives. The current sliding-window loop demonstrates streaming logic over a saved test stream; it can be adapted to a live sensor feed.
