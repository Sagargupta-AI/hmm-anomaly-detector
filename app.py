"""Streamlit dashboard for the HMM machine sensor anomaly detector."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "hmm_detector.joblib"
TEST_PATH = ROOT / "data" / "test_stream.csv"

st.set_page_config(page_title="HMM Machine Anomaly Detector", page_icon="📈", layout="wide")
st.title("Machine Sensor Anomaly Detection")
st.write("Gaussian Hidden Markov Model (HMM) with sliding-window anomaly detection.")

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run the training steps locally and upload the models/hmm_detector.joblib file to GitHub.")
    st.stop()

bundle = load_bundle()
st.sidebar.header("Detection settings")
window_size = st.sidebar.slider("Window size", min_value=10, max_value=150,
                                value=int(bundle["window_size"]), step=5)
threshold = st.sidebar.number_input("Anomaly threshold (average log-likelihood)",
                                    value=float(bundle["threshold"]), format="%.5f")

uploaded = st.file_uploader("Upload sensor CSV (must contain temperature and vibration columns)", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    if not TEST_PATH.exists():
        st.info("Upload a CSV containing temperature and vibration columns to begin.")
        st.stop()
    df = pd.read_csv(TEST_PATH)

features = bundle["features"]
missing = [c for c in features if c not in df.columns]
if missing:
    st.error(f"CSV is missing required columns: {', '.join(missing)}")
    st.stop()

X = bundle["scaler"].transform(df[features].astype(float).to_numpy())
scores = np.full(len(X), np.nan)
flags = np.zeros(len(X), dtype=int)
model = bundle["model"]

if len(X) >= window_size:
    for end in range(window_size, len(X) + 1):
        start = end - window_size
        score = model.score(X[start:end]) / window_size
        scores[end - 1] = score
        if score < threshold:
            flags[start:end] = 1

df = df.copy()
df["anomaly_score"] = scores
df["predicted_anomaly"] = flags

c1, c2, c3 = st.columns(3)
c1.metric("Selected hidden states", bundle["n_states"])
c2.metric("Flagged readings", f"{int(flags.sum()):,} / {len(flags):,}")
c3.metric("Anomaly threshold", f"{threshold:.4f}")

fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
x = np.arange(len(df))
for ax, col, label in zip(axes, features, ["Temperature", "Vibration"]):
    ax.plot(x, df[col], linewidth=0.9, label=label)
    ax.fill_between(x, 0, 1, where=flags.astype(bool),
                    transform=ax.get_xaxis_transform(),
                    color="red", alpha=0.2, label="Detected anomaly")
    ax.set_ylabel(label)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
axes[-1].set_xlabel("Time step")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

st.subheader("Detection results")
st.dataframe(df.tail(100), use_container_width=True)
st.download_button("Download detection results CSV",
                   data=df.to_csv(index=False).encode("utf-8"),
                   file_name="detection_results.csv",
                   mime="text/csv")
