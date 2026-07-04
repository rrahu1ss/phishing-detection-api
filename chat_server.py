from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from datetime import datetime
import sqlite3
import joblib
import os
import numpy as np
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import re

# ---------------- CONFIG ----------------
DB_PATH = "messages.db"
MODEL_PATH = Path("phishing_model.joblib")
DATASET_PATH = Path("phishing_dataset.csv")
VERSION_FILE = Path("model_version.txt")

app = FastAPI(title="Phishing Detection Server")

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
    CREATE TABLE IF NOT EXISTS messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        text TEXT NOT NULL,
        label TEXT,
        probability REAL,
        model_version TEXT,
        created_at TEXT
    )
    """)
    conn.commit()
    conn.close()

def save_message(text, label, probability, model_version):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO messages (text,label,probability,model_version,created_at) VALUES (?,?,?,?,?)",
        (text, label, probability, model_version, datetime.utcnow().isoformat())
    )
    conn.commit()
    msg_id = cur.lastrowid
    conn.close()
    return msg_id

def fetch_last(n=1):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id,text,label,probability,model_version,created_at FROM messages ORDER BY id DESC LIMIT ?", (n,))
    rows = cur.fetchall()
    conn.close()
    return rows

def fetch_by_id(msg_id):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("SELECT id,text,label,probability,model_version,created_at FROM messages WHERE id=?", (msg_id,))
    row = cur.fetchone()
    conn.close()
    return row

# ---------------- MODEL ----------------
model = None
MODEL_VERSION = "ml_v1"

def read_version():
    if VERSION_FILE.exists():
        return VERSION_FILE.read_text().strip()
    else:
        VERSION_FILE.write_text("ml_v1")
        return "ml_v1"

def bump_version(current_version):
    match = re.search(r"(\d+)$", current_version)
    if match:
        num = int(match.group(1)) + 1
        new_version = re.sub(r"\d+$", str(num), current_version)
    else:
        new_version = current_version + "_v2"
    VERSION_FILE.write_text(new_version)
    return new_version

def load_model():
    global model, MODEL_VERSION
    MODEL_VERSION = read_version()
    if MODEL_PATH.exists():
        model = joblib.load(MODEL_PATH)
        print(f"[+] Loaded ML model: {MODEL_PATH} ({MODEL_VERSION})")
    else:
        print("[!] Model file not found. Place phishing_model.joblib in the same directory.")
        model = None

# ---------------- RETRAIN FUNCTION ----------------
def retrain_model():
    """Train a TFIDF + LogisticRegression model using phishing_dataset.csv"""
    if not DATASET_PATH.exists():
        raise FileNotFoundError("Dataset file phishing_dataset.csv not found.")

    df = pd.read_csv(DATASET_PATH, encoding_errors="ignore")
    df = df.dropna(subset=["text", "label"]).reset_index(drop=True)

    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("clf", LogisticRegression(max_iter=300, n_jobs=-1))
    ])

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)

    joblib.dump(pipeline, MODEL_PATH)
    new_version = bump_version(read_version())
    print(f"[+] Model retrained. Version: {new_version}, Accuracy: {acc:.3f}")

    # Reload model into memory
    load_model()

    return {"accuracy": round(acc, 3), "train_size": len(X_train), "test_size": len(X_test), "new_version": new_version}

# ---------------- SCHEMAS ----------------
class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    id: int
    text: str
    label: str
    probability: float
    model_version: str
    created_at: str

# ---------------- ROUTES ----------------
@app.on_event("startup")
def startup_event():
    init_db()
    load_model()

@app.get("/")
def home():
    return {
        "message": "Phishing Detection API Running",
        "endpoints": ["/predict", "/last", "/history", "/retrain", "/health", "/explain"],
        "current_model_version": MODEL_VERSION
    }

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None, "model_version": MODEL_VERSION}

@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    if not model:
        raise HTTPException(status_code=500, detail="ML model not loaded")

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")

    prediction = model.predict([text])[0]
    probs = model.predict_proba([text])[0]

    # Find phishing probability
    classes = list(model.classes_)
    phish_idx = None
    for i, c in enumerate(classes):
        if str(c).lower() in ("1", "phish", "phishing", "true", "yes"):
            phish_idx = i
            break
    if phish_idx is None:
        phish_idx = int(np.argmax(probs))

    phishing_prob = float(probs[phish_idx])
    label = "phishing" if phishing_prob >= 0.5 else "safe"

    msg_id = save_message(text, label, phishing_prob, MODEL_VERSION)
    created_at = datetime.utcnow().isoformat()

    return PredictResponse(
        id=msg_id,
        text=text,
        label=label,
        probability=phishing_prob,
        model_version=MODEL_VERSION,
        created_at=created_at
    )

@app.get("/last")
def get_last():
    rows = fetch_last(1)
    if not rows:
        return {}
    id_, text, label, prob, version, created_at = rows[0]
    return {"id": id_, "text": text, "label": label, "probability": prob, "model_version": version, "created_at": created_at}

@app.get("/history")
def get_history(limit: int = 20):
    rows = fetch_last(limit)
    return [
        {"id": r[0], "text": r[1], "label": r[2], "probability": r[3], "model_version": r[4], "created_at": r[5]}
        for r in rows
    ]

@app.get("/message/{msg_id}")
def get_message(msg_id: int):
    row = fetch_by_id(msg_id)
    if not row:
        raise HTTPException(status_code=404, detail="Message not found")
    id_, text, label, prob, version, created_at = row
    return {"id": id_, "text": text, "label": label, "probability": prob, "model_version": version, "created_at": created_at}

@app.post("/retrain")
def retrain_endpoint():
    try:
        result = retrain_model()
        return {
            "message": "Model retrained successfully",
            "accuracy": result["accuracy"],
            "train_samples": result["train_size"],
            "test_samples": result["test_size"],
            "new_version": result["new_version"],
            "model_path": str(MODEL_PATH)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/explain")
def explain(payload: PredictRequest):
    """Simple explanation: show which words most influenced prediction"""
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded")

    vectorizer = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    words = payload.text.lower().split()

    vocab = vectorizer.vocabulary_
    important = [w for w in words if w in vocab]

    if not important:
        return {"message": "No significant phishing terms found."}

    feature_weights = {w: float(clf.coef_[0][vocab[w]]) for w in important}
    sorted_features = dict(sorted(feature_weights.items(), key=lambda x: abs(x[1]), reverse=True))

    return {"important_words": sorted_features, "note": "Positive weight → phishing influence", "model_version": MODEL_VERSION}
