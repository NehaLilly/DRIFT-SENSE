# DriftSense — Behavioral Drift Detection

## Project Structure

```
DriftSense/
├── index.html          ← Main frontend (single-page app)
├── styles.css          ← All styles
├── script.js           ← Navigation + CSV parsing + client-side ML + chart rendering
└── backend/
    ├── main.py         ← FastAPI backend (POST /analyze)
    └── requirements.txt
```

---

## Frontend (No Backend Needed for Demo)

Open with **VS Code Live Server** (right-click `index.html` → Open with Live Server).

- **Home** — Hero + feature strip
- **Dashboard** — Upload CSV or click "Use Synthetic Demo Data"
- **About** — Research context, pipeline, team

The frontend includes a full **client-side ML simulation** (Isolation Forest scoring, AE error proxy, KMeans bucketing) so it works entirely without the backend for demos.

---

## Backend (FastAPI — Real ML)

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

API runs at `http://localhost:8000`

**Endpoint:** `POST /analyze`  
- Body: `multipart/form-data`, field name `file`, value = your CSV

**Expected CSV columns:**
- `App Usage Time (min/day)`
- `Screen On Time (hours/day)`
- `Data Usage (MB/day)`
- `Number of Apps Installed`

To wire the frontend to the backend, open `script.js`, uncomment the `sendToBackend()` function at the bottom, and call it instead of the local `runAnalysis()` in `handleFile()`.

---

## Models

| Model | Purpose |
|---|---|
| Isolation Forest | Detects statistical anomalies — flags sessions far from the norm |
| Autoencoder (Keras) | Learns behavioral patterns; high reconstruction error = drift |
| KMeans | Groups users into behavioral clusters for cohort context |

---

## Research

Developed by **Neha Lilly Kishor** and **Tessa Theresa Ranjith**  
Final Year Honours Project · Machine Learning & Digital Health · SDG 3
