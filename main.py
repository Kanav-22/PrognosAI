# ============================================================
# PrognosAI — main.py (Final Clean Version)
# Run: uvicorn main:app --host 0.0.0.0 --port 8000
# ============================================================

import sqlite3, json, time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import scipy.signal
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

# ── CONFIGURATION ─────────────────────────────────────────────
import os
from dotenv import load_dotenv
load_dotenv()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
DB_PATH    = BASE_DIR / "database" / "prognosai.db"
CHROMA_DIR = BASE_DIR / "chroma_db"
DEVICE     = torch.device("cpu")

# ── CNN ───────────────────────────────────────────────────────
class FaultCNN(nn.Module):
    def __init__(self, n_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.5), nn.Linear(256, n_classes)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

# ── LSTM ──────────────────────────────────────────────────────
class RUL_LSTM(nn.Module):
    def __init__(self, n_features, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(64, 1), nn.Sigmoid())
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ── KNOWLEDGE BASE ────────────────────────────────────────────
KNOWLEDGE_DOCS = [
    """
    BEARING FAULT TYPES AND CHARACTERISTICS

    Normal Bearing: Smooth low-amplitude vibration. Clean horizontal spectrogram band.
    Kurtosis near 3. No impacts detected. Action: Routine inspection in 90 days.

    Inner Race Fault: Damage on inner ring. Impacts at Ball Pass Frequency Inner.
    Multiple scattered spectrogram bands. Kurtosis above 10. Amplitude up 20-40%.
    Inspect within 7 days. Causes: Misalignment, corrosion, improper installation.

    Ball Fault: Damage on rolling elements. Impacts at Ball Spin Frequency.
    Two characteristic bright spectrogram spots. Kurtosis 8-15.
    Inspect within 14 days. Monitor vibration trend closely.

    Outer Race Fault: Damage on outer ring. Consistent impacts at Ball Pass Frequency Outer.
    Single elongated spectrogram region. Most common fault type.
    Kurtosis above 15 in advanced stages. Urgent maintenance within 3-5 days.
    """,
    """
    MAINTENANCE RECOMMENDATIONS BY SEVERITY

    RUL above 80 cycles: Early degradation. Schedule maintenance in 30 days.
    Increase monitoring frequency. Check and replenish lubrication.

    RUL 40-80 cycles: Moderate degradation. Prepare replacement bearing.
    Schedule maintenance within 14 days. Monitor temperature and vibration.

    RUL 10-40 cycles: Advanced degradation. Plan maintenance within 7 days.
    Monitor every 4 hours. Prepare for possible unplanned downtime.

    RUL below 10 cycles: Critical. Stop machine at earliest safe opportunity.
    Emergency maintenance required. Risk of catastrophic failure.
    Typical bearing replacement takes 2-4 hours.
    """,
    """
    REMAINING USEFUL LIFE INTERPRETATION — NASA CMAPSS ENGINE DATA

    RUL 100-125 cycles: Normal operation. No maintenance action required.
    RUL 60-100 cycles: Early degradation. Borescope inspection recommended.
    RUL 30-60 cycles: Moderate degradation. Shop visit within 30 cycles.
    RUL 10-30 cycles: Advanced degradation. Mandatory engineering review.
    RUL below 10 cycles: Critical. Immediate removal from service required.
    """,
    """
    ISO 13374 CONDITION MONITORING STANDARDS

    Sampling rates of 10-50 kHz standard for bearing fault detection.
    Alert threshold: 25 percent increase from baseline RMS.
    Alarm threshold: 100 percent increase from baseline RMS.
    Danger threshold: 200 percent increase from baseline RMS.
    All measurements must include timestamp, machine ID, operating speed and load.
    """,
    """
    LUBRICATION AND PREVENTIVE MAINTENANCE

    Lubrication causes 36 percent of premature bearing failures.
    Use lithium-based grease for temperatures up to 120 degrees C.
    Never mix grease types. Bearing housing must not exceed 70 degrees C above ambient.
    Sudden temperature rise above 10 degrees C indicates lubrication failure.
    Use induction heaters at 80-100 degrees C for bearing installation. Never open flame.
    """
]

# ── APP ───────────────────────────────────────────────────────
app = FastAPI(title="PrognosAI", description="Industrial Fault Intelligence System", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

cnn_model = lstm_model = cnn_config = lstm_config = rag_chain = None


@app.on_event("startup")
async def startup_event():
    global cnn_model, lstm_model, cnn_config, lstm_config, rag_chain

    print("\n" + "="*55)
    print("  PrognosAI — Starting up")
    print("="*55)

    # CNN
    cnn_path = MODELS_DIR / "cnn_fault_classifier.pt"
    if cnn_path.exists():
        ck = torch.load(str(cnn_path), map_location=DEVICE)
        cnn_config = ck
        cnn_model = FaultCNN(n_classes=ck["n_classes"]).to(DEVICE)
        cnn_model.load_state_dict(ck["model_state_dict"])
        cnn_model.eval()
        print(f"  ✓ CNN loaded — {ck['label_encoder_classes']}")
    else:
        print(f"  ✗ CNN not found: {cnn_path}")

    # LSTM
    lstm_path = MODELS_DIR / "lstm_rul_predictor.pt"
    if lstm_path.exists():
        ck = torch.load(str(lstm_path), map_location=DEVICE)
        lstm_config = ck
        lstm_model = RUL_LSTM(ck["n_features"], ck["hidden_size"], ck["num_layers"]).to(DEVICE)
        # Fix key naming mismatch between training and inference
        sd = {k.replace("regressor.", "fc."): v for k, v in ck["model_state_dict"].items()}
        lstm_model.load_state_dict(sd)
        lstm_model.eval()
        print(f"  ✓ LSTM loaded — RUL cap: {ck['rul_cap']}")
    else:
        print(f"  ✗ LSTM not found: {lstm_path}")

    # RAG
    print("  Building RAG knowledge base...")
    try:
        embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
        splitter   = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        docs = [Document(page_content=chunk)
                for text in KNOWLEDGE_DOCS
                for chunk in splitter.split_text(text.strip())]
        vectorstore = Chroma.from_documents(docs, embedding=embeddings,
                                            persist_directory=str(CHROMA_DIR))
        llm = ChatGroq(api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant",
                       temperature=0.1, max_tokens=512)
        rag_chain = (vectorstore, llm)
        print("  ✓ RAG ready")
    except Exception as e:
        print(f"  ✗ RAG failed: {e}")

    # DB
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(DB_PATH))
    con.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, machine_id TEXT, pred_type TEXT,
        result TEXT, confidence REAL, details TEXT)""")
    con.commit(); con.close()
    print("  ✓ Database ready")
    print("="*55)
    print("  http://localhost:8000/docs")
    print("="*55 + "\n")


# ── HELPERS ───────────────────────────────────────────────────
def make_spectrogram(signal, img_size=64):
    sig = np.array(signal, dtype=np.float32)
    _, _, Sxx = scipy.signal.spectrogram(sig, fs=12000, nperseg=128, noverlap=64)
    Sxx_log  = np.log1p(Sxx)
    Sxx_norm = (Sxx_log - Sxx_log.min()) / (Sxx_log.max() - Sxx_log.min() + 1e-8)
    img = Image.fromarray((Sxx_norm * 255).astype(np.uint8)).resize((img_size, img_size))
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.tensor(arr).unsqueeze(0).unsqueeze(0)

def save_history(machine_id, pred_type, result, confidence, details):
    try:
        con = sqlite3.connect(str(DB_PATH))
        con.execute("INSERT INTO predictions (timestamp,machine_id,pred_type,result,confidence,details) VALUES (?,?,?,?,?,?)",
                    (datetime.now().isoformat(), machine_id, pred_type, str(result), float(confidence), details))
        con.commit(); con.close()
    except Exception:
        pass


# ── SCHEMAS ───────────────────────────────────────────────────
class FaultRequest(BaseModel):
    machine_id : str
    signal     : List[float]

class RULRequest(BaseModel):
    machine_id      : str
    sensor_sequence : List[List[float]]

class ChatRequest(BaseModel):
    question : str
    context  : Optional[str] = None

class DemoRequest(BaseModel):
    machine_id : str = "DEMO-001"


# ── ENDPOINTS ─────────────────────────────────────────────────
@app.get("/health")
def health():
    return {
        "status"      : "running",
        "cnn_loaded"  : cnn_model is not None,
        "lstm_loaded" : lstm_model is not None,
        "rag_ready"   : rag_chain is not None,
        "timestamp"   : datetime.now().isoformat(),
        "cnn_classes" : cnn_config["label_encoder_classes"] if cnn_config else [],
        "lstm_rul_cap": lstm_config["rul_cap"] if lstm_config else None,
        "cnn_accuracy": cnn_config["test_accuracy"] if cnn_config else None,
        "lstm_rmse"   : lstm_config["test_rmse"] if lstm_config else None,
    }


@app.post("/predict/fault")
def predict_fault(req: FaultRequest):
    if cnn_model is None: raise HTTPException(503, "CNN not loaded")
    if len(req.signal) < 512: raise HTTPException(400, f"Need 512+ samples")
    try:
        tensor = make_spectrogram(req.signal[:1024], cnn_config.get("img_size", 64))
        with torch.no_grad():
            logits   = cnn_model(tensor.to(DEVICE))
            probs    = torch.softmax(logits, dim=1)[0].tolist()
            pred_idx = int(torch.argmax(logits, dim=1).item())
        pred_class = cnn_config["label_encoder_classes"][pred_idx]
        confidence = probs[pred_idx]
        result = {
            "machine_id" : req.machine_id,
            "fault_class": pred_class,
            "confidence" : round(confidence, 4),
            "all_probs"  : {c: round(p, 4) for c, p in zip(cnn_config["label_encoder_classes"], probs)},
            "is_faulty"  : pred_class != "Normal",
            "severity"   : "none" if pred_class == "Normal" else ("high" if confidence > 0.85 else "medium"),
            "timestamp"  : datetime.now().isoformat()
        }
        save_history(req.machine_id, "fault", pred_class, confidence, json.dumps(result["all_probs"]))
        return result
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/predict/rul")
def predict_rul(req: RULRequest):
    if lstm_model is None: raise HTTPException(503, "LSTM not loaded")
    seq_len = lstm_config["seq_len"]; n_feat = lstm_config["n_features"]; rul_cap = lstm_config["rul_cap"]
    if len(req.sensor_sequence) != seq_len: raise HTTPException(400, f"Need {seq_len} timesteps")
    if len(req.sensor_sequence[0]) != n_feat: raise HTTPException(400, f"Need {n_feat} features")
    try:
        tensor = torch.tensor(np.array(req.sensor_sequence, dtype=np.float32)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            rul_norm = lstm_model(tensor).item()
            rul_pred = rul_norm * rul_cap
        health  = "good" if rul_pred > 80 else ("degrading" if rul_pred > 40 else ("poor" if rul_pred > 10 else "critical"))
        urgency = "routine" if rul_pred > 80 else ("schedule_soon" if rul_pred > 40 else ("urgent" if rul_pred > 10 else "immediate"))
        result = {"machine_id": req.machine_id, "rul_cycles": round(rul_pred, 1),
                  "rul_normalized": round(rul_norm, 4), "rul_cap": rul_cap,
                  "health_status": health, "urgency": urgency,
                  "life_remaining_pct": round(rul_norm * 100, 1),
                  "timestamp": datetime.now().isoformat()}
        save_history(req.machine_id, "rul", health, rul_norm, json.dumps({"rul_cycles": round(rul_pred, 1)}))
        return result
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/predict/demo")
def predict_demo(req: DemoRequest):
    try:
        np.random.seed(42)
        t   = np.linspace(0, 1024/12000, 1024)
        sig = np.sin(2*np.pi*2000*t) + 0.3*np.sin(2*np.pi*3500*t) + 0.5*np.random.randn(1024)
        for k in range(0, 1024, 60):
            end = min(k + 8, 1024)
            sig[k:end] += 2.0 * np.exp(-np.linspace(0, 3, end - k))

        fault_result = None
        if cnn_model is not None:
            tensor = make_spectrogram(sig.tolist())
            with torch.no_grad():
                logits   = cnn_model(tensor.to(DEVICE))
                probs    = torch.softmax(logits, dim=1)[0].tolist()
                pred_idx = int(torch.argmax(logits, dim=1).item())
            fault_result = {
                "fault_class": cnn_config["label_encoder_classes"][pred_idx],
                "confidence" : round(probs[pred_idx], 4),
                "all_probs"  : {c: round(p, 4) for c, p in zip(cnn_config["label_encoder_classes"], probs)}
            }

        rul_result = None
        if lstm_model is not None:
            data = np.clip(
                np.random.uniform(0.4, 0.6, (lstm_config["seq_len"], lstm_config["n_features"]))
                + np.random.normal(0, 0.02, (lstm_config["seq_len"], lstm_config["n_features"])),
                0, 1).astype(np.float32)
            tensor = torch.tensor(data).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                rul_norm = lstm_model(tensor).item()
                rul_pred = rul_norm * lstm_config["rul_cap"]
            rul_result = {"rul_cycles": round(rul_pred, 1),
                          "life_remaining_pct": round(rul_norm * 100, 1),
                          "health_status": "degrading" if rul_pred < 80 else "good"}

        save_history(req.machine_id, "demo", "demo_run", 1.0, "{}")
        return {"machine_id": req.machine_id, "mode": "demo",
                "fault_analysis": fault_result, "rul_analysis": rul_result,
                "timestamp": datetime.now().isoformat()}
    except Exception as e:
        raise HTTPException(500, f"Demo error: {str(e)}")


@app.post("/chat")
def chat(req: ChatRequest):
    if rag_chain is None: raise HTTPException(503, "RAG not ready")
    try:
        vectorstore, llm = rag_chain
        question = f"Context: {req.context}\n\nQuestion: {req.question}" if req.context else req.question
        docs     = vectorstore.similarity_search(question, k=3)
        context  = "\n\n".join([d.page_content for d in docs])
        prompt   = (f"You are an industrial maintenance expert. "
                    f"Use the context to answer concisely.\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:")
        start    = time.time()
        response = llm.invoke(prompt)
        return {"question": req.question, "answer": response.content,
                "response_time": round(time.time() - start, 2),
                "timestamp": datetime.now().isoformat()}
    except Exception as e:
        raise HTTPException(500, str(e))


@app.get("/history")
def get_history(machine_id: Optional[str] = None, limit: int = 50):
    con = sqlite3.connect(str(DB_PATH))
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT * FROM predictions WHERE machine_id=? ORDER BY id DESC LIMIT ?" if machine_id
        else "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
        (machine_id, limit) if machine_id else (limit,)).fetchall()
    con.close()
    return [dict(r) for r in rows]


@app.get("/machines")
def get_machines():
    con  = sqlite3.connect(str(DB_PATH))
    rows = con.execute("SELECT DISTINCT machine_id, COUNT(*) as n, MAX(timestamp) as last FROM predictions GROUP BY machine_id").fetchall()
    con.close()
    return [{"machine_id": r[0], "n_predictions": r[1], "last_seen": r[2]} for r in rows]


@app.delete("/history/{record_id}")
def delete_history(record_id: int):
    con = sqlite3.connect(str(DB_PATH))
    con.execute("DELETE FROM predictions WHERE id=?", (record_id,))
    con.commit(); con.close()
    return {"deleted": record_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)