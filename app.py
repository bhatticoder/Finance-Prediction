from __future__ import annotations

import os
import json
import shutil
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional
import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MARKET_SYMBOL = "SPY"
LOOKBACK = 5
DEFAULT_ROWS = 48
FEATURE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
MODEL_NAMES = Literal["gru", "lstm", "rnn"]

MODEL_PATHS = {
    "gru": MODEL_DIR / "gru_weights.npz",
    "lstm": MODEL_DIR / "lstm_weights.npz",
    "rnn": MODEL_DIR / "rnn_weights.npz",
}

RESULTS_PATHS = {
    "gru": RESULTS_DIR / "gru.csv",
    "lstm": RESULTS_DIR / "lstm_final_results.csv",
    "rnn": RESULTS_DIR / "rnn_stable_results.csv",
}

app = FastAPI(title="MarketMind AI", version="2.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

class PredictionRequest(BaseModel):
    features: Optional[list[list[float]]] = Field(
        default=None,
        description="Window of OHLCV rows. The latest 5 rows are used for prediction.",
    )

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

@lru_cache(maxsize=3)
def _load_model(model_name: str):
    path = MODEL_PATHS[model_name]
    if not path.exists():
        raise HTTPException(status_code=500, detail=f"Numpy model weights for {model_name} not found.")
    
    return np.load(path)

def _normalize_window(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != len(FEATURE_COLUMNS):
        raise HTTPException(
            status_code=400,
            detail=f"Expected a 2D window with {len(FEATURE_COLUMNS)} features.",
        )

    mean = array.mean(axis=0, keepdims=True)
    std = array.std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    return (array - mean) / std

def _fetch_live_market_data(rows: int = DEFAULT_ROWS) -> pd.DataFrame:
    history = yf.download(
        MARKET_SYMBOL,
        period="7d",
        interval="1h",
        auto_adjust=True,
        progress=False,
        threads=False,
    )

    if history is None or history.empty:
        raise HTTPException(status_code=503, detail="Unable to fetch live market data right now.")

    history = history.reset_index()
    timestamp_col = "Datetime" if "Datetime" in history.columns else "Date"
    history = history.rename(columns={timestamp_col: "timestamp"})

    if isinstance(history.columns, pd.MultiIndex):
        history.columns = [col[0] if isinstance(col, tuple) else col for col in history.columns]

    history = history[["timestamp", "Open", "High", "Low", "Close", "Volume"]].copy()
    history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True, errors="coerce")
    history = history.dropna(subset=["timestamp", "Open", "High", "Low", "Close"])
    history["Volume"] = pd.to_numeric(history["Volume"], errors="coerce").fillna(0)
    history = history.sort_values("timestamp").tail(rows).reset_index(drop=True)

    previous_close = history["Close"].shift(1)
    history["change_pct"] = ((history["Close"] - previous_close) / previous_close * 100).replace([np.inf, -np.inf], np.nan)
    history["change_pct"] = history["change_pct"].fillna(0.0)
    history["direction"] = (history["change_pct"] >= 0).astype(int)

    return history


def _records_for_frontend(df: pd.DataFrame) -> list[dict]:
    records: list[dict] = []
    for row in df.itertuples(index=False):
        records.append(
            {
                "timestamp": pd.Timestamp(row.timestamp).isoformat(),
                "Open": round(float(row.Open), 4),
                "High": round(float(row.High), 4),
                "Low": round(float(row.Low), 4),
                "Close": round(float(row.Close), 4),
                "Volume": int(float(row.Volume)),
                "change_pct": round(float(row.change_pct), 4),
                "direction": int(row.direction),
            }
        )
    return records


def _prepare_prediction_window(features: np.ndarray) -> np.ndarray:
    if features.shape[0] < LOOKBACK:
        raise HTTPException(status_code=400, detail=f"Need at least {LOOKBACK} rows of data for prediction.")
    window = features[-LOOKBACK:]
    return _normalize_window(window)

def predict_gru_numpy(x_seq, npz):
    w, u, b = npz['gru_0'], npz['gru_1'], npz['gru_2']
    units = u.shape[0]
    h = np.zeros(units)
    b_w, b_u = b[0], b[1]
    
    for t in range(x_seq.shape[0]):
        x = x_seq[t]
        z_r_w = np.dot(x, w[:, :2*units]) + b_w[:2*units]
        z_r_u = np.dot(h, u[:, :2*units]) + b_u[:2*units]
        gates = sigmoid(z_r_w + z_r_u)
        z, r = gates[:units], gates[units:]
        
        c_w = np.dot(x, w[:, 2*units:]) + b_w[2*units:]
        c_u = r * (np.dot(h, u[:, 2*units:]) + b_u[2*units:])
        h_tilde = np.tanh(c_w + c_u)
        h = z * h + (1 - z) * h_tilde
        
    gamma, beta, mean, var = npz['batch_normalization_0'], npz['batch_normalization_1'], npz['batch_normalization_2'], npz['batch_normalization_3']
    h = (h - mean) / np.sqrt(var + 1e-3) * gamma + beta
    
    out = np.dot(h, npz['dense_0']) + npz['dense_1']
    out = np.maximum(0, out)
    out = np.dot(out, npz['dense_1_0']) + npz['dense_1_1']
    return sigmoid(out)[0]

def predict_lstm_numpy(x_seq, npz):
    w, u, b = npz['lstm_13_0'], npz['lstm_13_1'], npz['lstm_13_2']
    units = u.shape[0]
    h, c = np.zeros(units), np.zeros(units)
    
    for t in range(x_seq.shape[0]):
        x = x_seq[t]
        z = np.dot(x, w) + np.dot(h, u) + b
        i, f = sigmoid(z[:units]), sigmoid(z[units:2*units])
        c_tilde, o = np.tanh(z[2*units:3*units]), sigmoid(z[3*units:])
        c = f * c + i * c_tilde
        h = o * np.tanh(c)
        
    out = np.maximum(0, np.dot(h, npz['dense_26_0']) + npz['dense_26_1'])
    return sigmoid(np.dot(out, npz['dense_27_0']) + npz['dense_27_1'])[0]

def predict_rnn_numpy(x_seq, npz):
    w, u, b = npz['simple_rnn_4_0'], npz['simple_rnn_4_1'], npz['simple_rnn_4_2']
    h = np.zeros(u.shape[0])
    for t in range(x_seq.shape[0]):
        h = np.tanh(np.dot(x_seq[t], w) + np.dot(h, u) + b)
    out = np.maximum(0, np.dot(h, npz['dense_8_0']) + npz['dense_8_1'])
    return sigmoid(np.dot(out, npz['dense_9_0']) + npz['dense_9_1'])[0]


def _predict_direction(model_name: str, features: np.ndarray) -> dict:
    npz = _load_model(model_name)
    prepared = _prepare_prediction_window(features)
    
    if model_name == "gru":
        probability = float(predict_gru_numpy(prepared, npz))
    elif model_name == "lstm":
        probability = float(predict_lstm_numpy(prepared, npz))
    else:
        probability = float(predict_rnn_numpy(prepared, npz))
    
    direction = "up" if probability >= 0.5 else "down"
    confidence = probability if direction == "up" else 1 - probability

    return {
        "model": model_name,
        "direction": direction,
        "probability_up": round(probability, 6),
        "confidence": round(confidence, 6),
        "lookback": LOOKBACK,
        "symbol": MARKET_SYMBOL,
        "timeframe": "1h",
    }


def _parse_metrics(model_name: str) -> dict:
    path = RESULTS_PATHS[model_name]
    if not path.exists():
        return {"model": model_name, "accuracy": None, "f1_score": None, "precision": None, "recall": None, "loss": None}

    try:
        df = pd.read_csv(path)
    except Exception:
        return {"model": model_name, "accuracy": None, "f1_score": None, "precision": None, "recall": None, "loss": None}

    last = df.iloc[-1].to_dict()

    accuracy = last.get("accuracy", last.get("val_accuracy"))
    if model_name == "gru" and pd.isna(accuracy):
        accuracy = df.get("val_accuracy", pd.Series(dtype=float)).dropna().max() if "val_accuracy" in df else None

    f1_score = last.get("f1_score")
    precision = last.get("precision")
    recall = last.get("recall")
    loss = last.get("loss", last.get("val_loss"))

    return {
        "model": model_name,
        "accuracy": None if pd.isna(accuracy) else round(float(accuracy), 4),
        "f1_score": None if pd.isna(f1_score) else round(float(f1_score), 4),
        "precision": None if pd.isna(precision) else round(float(precision), 4),
        "recall": None if pd.isna(recall) else round(float(recall), 4),
        "loss": None if pd.isna(loss) else round(float(loss), 4),
    }


@app.get("/", response_class=FileResponse)
def index():
    return FileResponse(STATIC_DIR / "dashboard.html")


@app.get("/dashboard", response_class=FileResponse)
def dashboard():
    return FileResponse(STATIC_DIR / "dashboard.html")


@app.get("/api/latest")
def api_latest(model: MODEL_NAMES = Query("gru")):
    df = _fetch_live_market_data()
    records = _records_for_frontend(df)
    return records


@app.post("/api/predict")
def api_predict(payload: PredictionRequest, model: MODEL_NAMES = Query("gru")):
    if payload.features is None:
        df = _fetch_live_market_data(rows=max(DEFAULT_ROWS, LOOKBACK))
        features = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    else:
        features = np.asarray(payload.features, dtype=np.float32)

    return _predict_direction(model, features)


@app.get("/api/metrics")
def api_metrics(model: MODEL_NAMES = Query("gru")):
    return _parse_metrics(model)


@app.get("/health")
def health():
    return {"status": "ok", "models": list(MODEL_PATHS.keys()), "symbol": MARKET_SYMBOL, "timeframe": "1h"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
