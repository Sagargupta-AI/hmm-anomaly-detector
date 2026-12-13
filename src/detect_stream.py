"""Score a continuous test stream using a sliding-window Gaussian HMM."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]

def main():
    bundle_path = ROOT / "models" / "hmm_detector.joblib"
    test_path = ROOT / "data" / "test_stream.csv"
    if not bundle_path.exists():
        raise FileNotFoundError("Train first: python src/train_detector.py")
    bundle = joblib.load(bundle_path)
    df = pd.read_csv(test_path)

    features = bundle["features"]
    window_size = bundle["window_size"]
    model = bundle["model"]
    scaler = bundle["scaler"]
    threshold = bundle["threshold"]

    X = scaler.transform(df[features].to_numpy(dtype=float))
    scores = np.full(len(X), np.nan)
    flags = np.zeros(len(X), dtype=int)

    # Each new sample completes one window. A window is anomalous when
    # its average log-likelihood is below the normal-training threshold.
    for end in range(window_size, len(X) + 1):
        start = end - window_size
        window_score = model.score(X[start:end]) / window_size
        scores[end - 1] = window_score
        if window_score < threshold:
            flags[start:end] = 1

    df["anomaly_score"] = scores
    df["predicted_anomaly"] = flags

    # Evaluate only for this synthetic labelled demonstration.
    y_true = df["is_anomaly"].to_numpy()
    valid = ~np.isnan(scores)
    tp = int(np.sum((flags == 1) & (y_true == 1)))
    fp = int(np.sum((flags == 1) & (y_true == 0)))
    fn = int(np.sum((flags == 0) & (y_true == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "detection_results.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    x = np.arange(len(df))
    axes[0].plot(x, df["temperature"], label="Temperature", linewidth=1)
    axes[0].set_ylabel("Temperature")
    axes[0].set_title("Machine sensor stream — detected anomaly regions")
    axes[0].legend(loc="upper left")
    axes[1].plot(x, df["vibration"], label="Vibration", linewidth=1)
    axes[1].set_ylabel("Vibration")
    axes[1].set_xlabel("Time step")
    axes[1].legend(loc="upper left")

    # Shade predicted anomaly intervals on both sensor plots.
    for ax in axes:
        ax.fill_between(x, 0, 1, where=flags.astype(bool),
                        transform=ax.get_xaxis_transform(),
                        color="red", alpha=0.18, label="Detected anomaly")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "anomaly_detection.png", dpi=160)
    plt.close(fig)

    print("\nDetection complete.")
    print(f"Threshold: {threshold:.4f}")
    print(f"Flagged rows: {int(flags.sum())} / {len(flags)}")
    print(f"Precision: {precision:.3f} | Recall: {recall:.3f}")
    print(f"Results: {out_dir / 'detection_results.csv'}")
    print(f"Plot:    {out_dir / 'anomaly_detection.png'}")

if __name__ == "__main__":
    main()
