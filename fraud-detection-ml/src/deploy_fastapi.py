from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "results" / "models" / "random_forest.joblib"

app = FastAPI(title="Fraud Detection API")

class Transaction(BaseModel):
    V1: float; V2: float; V3: float; V4: float; V5: float; V6: float; V7: float; V8: float; V9: float; V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float; V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float; V26: float; V27: float; V28: float
    Time: float
    Amount: float

model = joblib.load(MODEL_PATH)

@app.get("/")
def root():
    return {"message":"Fraud Detection API - RandomForest"}

@app.post("/predict")
def predict_tx(tx: Transaction):
    cols = [f"V{i}" for i in range(1,29)] + ["Time", "Amount"]
    data = [ getattr(tx, c) for c in cols ]
    X = np.array(data).reshape(1, -1)
    prob = float(model.predict_proba(X)[0,1])
    label = int(model.predict(X)[0])
    return {"fraud_probability": prob, "fraud_label": label}
