# ==========================================
# DriftSense · backend/main.py
# FastAPI backend — POST /analyze
# Run: uvicorn main:app --reload
# ==========================================

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import io
import traceback

# ML libraries
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense

# ─── App setup ────────────────────────────────────────────────────

app = FastAPI(title="DriftSense API", version="1.0.0")

# Allow all origins for local dev (tighten for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Column detection ─────────────────────────────────────────────

COLUMN_ALIASES = {
    "usage":  ["app usage time (min/day)", "app usage time", "usage time", "usage_time"],
    "screen": ["screen on time (hours/day)", "screen time", "screen_time", "screen on time"],
    "data":   ["data usage (mb/day)", "data usage", "data_usage"],
    "apps":   ["number of apps installed", "apps installed", "num_apps"],
}

def find_col(headers: list[str], key: str) -> str | None:
    hl = {h.lower(): h for h in headers}
    for alias in COLUMN_ALIASES[key]:
        if alias in hl:
            return hl[alias]
    return None

# ─── Autoencoder builder ──────────────────────────────────────────

def build_autoencoder(input_dim: int) -> Model:
    inp = Input(shape=(input_dim,))
    x   = Dense(16, activation="relu")(inp)
    x   = Dense(8,  activation="relu")(x)
    x   = Dense(4,  activation="relu")(x)
    x   = Dense(8,  activation="relu")(x)
    x   = Dense(16, activation="relu")(x)
    out = Dense(input_dim, activation="linear")(x)
    ae  = Model(inp, out)
    ae.compile(optimizer="adam", loss="mse")
    return ae

# ─── Core analysis function ───────────────────────────────────────

def run_drift_analysis(df: pd.DataFrame) -> dict:
    """
    Run Isolation Forest, Autoencoder, and KMeans on the dataframe.
    Returns a structured result dict.
    """

    headers = df.columns.tolist()

    usage_col  = find_col(headers, "usage")
    screen_col = find_col(headers, "screen")
    data_col   = find_col(headers, "data")
    apps_col   = find_col(headers, "apps")

    available = [c for c in [usage_col, screen_col, data_col, apps_col] if c is not None]

    if len(available) < 2:
        raise ValueError(
            f"Could not find required columns. Found: {headers}. "
            "Expected columns like: 'App Usage Time (min/day)', 'Screen On Time (hours/day)', "
            "'Data Usage (MB/day)', 'Number of Apps Installed'."
        )

    # Filter and clean
    df_clean = df[available].apply(pd.to_numeric, errors="coerce").dropna()
    if len(df_clean) < 10:
        raise ValueError("Dataset has too few valid rows (need at least 10).")

    X = df_clean.values
    n, d = X.shape

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Isolation Forest ──────────────────────────────────────
    contamination = min(0.15, max(0.01, 10 / n))
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
    iso.fit(X_scaled)

    iso_preds   = iso.predict(X_scaled)          # -1 = anomaly
    iso_scores  = iso.decision_function(X_scaled) # higher = more normal
    anomaly_mask = iso_preds == -1
    anomaly_pct  = round(float(anomaly_mask.mean() * 100), 2)

    # Normalize iso scores to 0-1 anomaly scale (1 = most anomalous)
    norm_scores = 1 - (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min() + 1e-9)

    # ── Autoencoder ───────────────────────────────────────────
    ae = build_autoencoder(d)
    ae.fit(
        X_scaled, X_scaled,
        epochs=40, batch_size=min(32, n), validation_split=0.15,
        verbose=0
    )
    X_recon   = ae.predict(X_scaled, verbose=0)
    recon_err = np.mean(np.square(X_scaled - X_recon), axis=1)
    ae_thresh = np.percentile(recon_err, 90)
    ae_anomalies = (recon_err > ae_thresh).mean()
    ae_error_pct = round(float(ae_anomalies * 100), 2)

    # ── KMeans ────────────────────────────────────────────────
    n_clusters = 3
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    cluster_labels = km.fit_predict(X_scaled)
    cluster_counts = [int((cluster_labels == k).sum()) for k in range(n_clusters)]
    dominant_cluster = int(np.argmax(cluster_counts))

    # ── Stability & Status ────────────────────────────────────
    drift_ratio    = float(anomaly_mask.mean())
    stability_score = round(max(0.0, min(1.0, 1.0 - drift_ratio * 1.35)), 4)

    if drift_ratio > 0.25:
        status = "drift"
    elif drift_ratio > 0.10:
        status = "shifting"
    else:
        status = "stable"

    # ── Trend data (up to 20 points) ─────────────────────────
    step = max(1, n // 20)
    trend_usage = [round(float(X[i, 0]), 1) for i in range(0, n, step)]
    anomaly_timeline = [round(float(norm_scores[i]), 3) for i in range(0, n, step)]

    # ── Top anomalies ─────────────────────────────────────────
    top_indices = np.argsort(norm_scores)[::-1][:5]
    top_anomalies = []
    for idx in top_indices:
        row = df_clean.iloc[int(idx)]
        record = {
            "userId": str(df.index[int(idx)]) if "User ID" not in df.columns else str(df.iloc[int(idx)].get("User ID", idx)),
            "usage":  round(float(row[usage_col]),  1) if usage_col else 0,
            "screen": round(float(row[screen_col]), 2) if screen_col else 0,
            "data":   round(float(row[data_col]),   1) if data_col else 0,
            "score":  round(float(norm_scores[idx]) * 3, 3)
        }
        top_anomalies.append(record)

    # ── Average metrics ───────────────────────────────────────
    avg_duration = round(float(df_clean[usage_col].mean()), 1) if usage_col else 0
    avg_sessions = max(1, n // 7)

    return {
        "status":         status,
        "stabilityScore": stability_score,
        "driftRatio":     round(drift_ratio, 4),
        "avgDuration":    avg_duration,
        "avgSessions":    avg_sessions,
        "isoForest": {
            "anomalyPct": anomaly_pct,
        },
        "autoEncoder": {
            "errorPct": ae_error_pct,
        },
        "kMeans": {
            "clusters":       cluster_counts,
            "dominantCluster": dominant_cluster,
        },
        "trendData": {
            "usage": trend_usage,
        },
        "anomalyTimeline": anomaly_timeline,
        "topAnomalies":    top_anomalies,
    }

# ─── Routes ───────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "DriftSense API is running.", "version": "1.0.0"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """
    Accept a CSV upload, run drift analysis, return JSON.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not parse CSV: {str(e)}")

    if df.empty:
        raise HTTPException(status_code=422, detail="Uploaded CSV is empty.")

    try:
        result = run_drift_analysis(df)
    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception:
        tb = traceback.format_exc()
        raise HTTPException(status_code=500, detail=f"Analysis failed:\n{tb}")

    return result


@app.get("/health")
def health():
    return {"status": "ok"}
