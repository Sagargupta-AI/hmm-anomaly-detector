"""Generate simulated machine sensor data for the HMM anomaly detector."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

def make_normal_sequence(n, rng):
    # Three normal operating modes with different sensor levels.
    means = np.array([[25.0, 3.0], [55.0, 5.0], [85.0, 7.0]])
    stds = np.array([[2.0, 0.35], [3.0, 0.45], [2.5, 0.40]])
    transition = np.array([[0.96, 0.04, 0.00],
                           [0.03, 0.94, 0.03],
                           [0.00, 0.05, 0.95]])
    states = np.zeros(n, dtype=int)
    states[0] = 0
    for i in range(1, n):
        states[i] = rng.choice(3, p=transition[states[i-1]])
    values = np.vstack([
        rng.normal(means[s], stds[s]) for s in states
    ])
    return values, states

def main():
    rng = np.random.default_rng(42)
    train, train_states = make_normal_sequence(3000, rng)
    test, test_states = make_normal_sequence(1800, rng)

    # Inject several abnormal patterns into the test stream.
    labels = np.zeros(len(test), dtype=int)
    anomaly_ranges = [(350, 410), (820, 875), (1250, 1325), (1580, 1635)]
    for start, end in anomaly_ranges:
        labels[start:end] = 1
        # Abnormal vibration/temperature behavior: shifted level + extra noise.
        test[start:end, 0] += 22 + rng.normal(0, 5, end-start)
        test[start:end, 1] += 3.5 + rng.normal(0, 1.0, end-start)

    train_df = pd.DataFrame(train, columns=["temperature", "vibration"])
    train_df["state_for_demo"] = train_states
    test_df = pd.DataFrame(test, columns=["temperature", "vibration"])
    test_df["is_anomaly"] = labels
    train_df.to_csv(DATA / "train_normal.csv", index=False)
    test_df.to_csv(DATA / "test_stream.csv", index=False)
    print(f"Created {DATA / 'train_normal.csv'} ({len(train_df)} rows)")
    print(f"Created {DATA / 'test_stream.csv'} ({len(test_df)} rows)")
    print("Test anomaly rows:", int(labels.sum()))

if __name__ == "__main__":
    main()
