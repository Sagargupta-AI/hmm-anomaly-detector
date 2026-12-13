"""Fit Gaussian HMM, select hidden-state count with BIC, and save detector."""
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["temperature", "vibration"]
WINDOW_SIZE = 50

def make_windows(data, size):
    return [data[i:i+size] for i in range(0, len(data)-size+1, size)]

def main():
    train_path = ROOT / "data" / "train_normal.csv"
    if not train_path.exists():
        raise FileNotFoundError("Run: python src/generate_data.py")
    df = pd.read_csv(train_path)
    raw = df[FEATURES].to_numpy(dtype=float)

    scaler = StandardScaler()
    X = scaler.fit_transform(raw)

    # Compare candidate state counts. Lower BIC is preferred.
    candidates = []
    for n_states in range(2, 6):
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="diag",
            n_iter=250,
            tol=1e-3,
            random_state=42,
            min_covar=1e-3,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X)
        bic = model.bic(X)
        candidates.append((bic, n_states, model))
        print(f"States={n_states} | BIC={bic:.2f} | converged={model.monitor_.converged}")

    candidates.sort(key=lambda item: item[0])
    best_bic, best_states, best_model = candidates[0]

    # Use non-overlapping normal training windows to estimate normal likelihood.
    windows = make_windows(X, WINDOW_SIZE)
    scores = np.array([best_model.score(w) / len(w) for w in windows])
    threshold = float(np.quantile(scores, 0.01))

    bundle = {
        "model": best_model,
        "scaler": scaler,
        "features": FEATURES,
        "window_size": WINDOW_SIZE,
        "threshold": threshold,
        "n_states": best_states,
        "bic": float(best_bic),
    }
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(bundle, model_dir / "hmm_detector.joblib")

    print("\nTraining complete.")
    print(f"Selected hidden states: {best_states} (lowest BIC)")
    print(f"Anomaly threshold (1st percentile): {threshold:.4f} average log-likelihood per row")
    print(f"Saved: {model_dir / 'hmm_detector.joblib'}")

if __name__ == "__main__":
    main()
