from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib

# ==================================================
# CONFIG
# ==================================================
MODEL_PATH = "cnn_bilstm_cicids2018_best.pth"
SCALER_PATH = "minmax_scaler.pkl"
LABEL_MAP_PATH = "label_mapping.csv"

NUM_FEATURES = 78
DEVICE = torch.device("cpu")

# ==================================================
# FEATURE ORDER (CRITICAL)
# ==================================================
FEATURE_ORDER = [
    "Dst Port", "Protocol", "Flow Duration", "Tot Fwd Pkts", "Tot Bwd Pkts",
    "TotLen Fwd Pkts", "TotLen Bwd Pkts",
    "Fwd Pkt Len Max", "Fwd Pkt Len Min", "Fwd Pkt Len Mean", "Fwd Pkt Len Std",
    "Bwd Pkt Len Max", "Bwd Pkt Len Min", "Bwd Pkt Len Mean", "Bwd Pkt Len Std",
    "Flow Byts/s", "Flow Pkts/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Tot", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Tot", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Len", "Bwd Header Len",
    "Fwd Pkts/s", "Bwd Pkts/s",
    "Pkt Len Min", "Pkt Len Max", "Pkt Len Mean", "Pkt Len Std", "Pkt Len Var",
    "FIN Flag Cnt", "SYN Flag Cnt", "RST Flag Cnt", "PSH Flag Cnt", "ACK Flag Cnt",
    "URG Flag Cnt", "CWE Flag Count", "ECE Flag Cnt",
    "Down/Up Ratio",
    "Pkt Size Avg",
    "Fwd Seg Size Avg", "Bwd Seg Size Avg",
    "Fwd Byts/b Avg", "Fwd Pkts/b Avg", "Fwd Blk Rate Avg",
    "Bwd Byts/b Avg", "Bwd Pkts/b Avg", "Bwd Blk Rate Avg",
    "Subflow Fwd Pkts", "Subflow Fwd Byts",
    "Subflow Bwd Pkts", "Subflow Bwd Byts",
    "Init Fwd Win Byts", "Init Bwd Win Byts",
    "Fwd Act Data Pkts", "Fwd Seg Size Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min"
]

# ==================================================
# LOAD SCALER
# ==================================================
scaler = joblib.load(SCALER_PATH)

# ==================================================
# LOAD LABEL MAPPING (Encoded → Label)
# ==================================================
label_df = pd.read_csv(LABEL_MAP_PATH, header=None)
label_map = dict(zip(label_df[1], label_df[0]))

# ==================================================
# MODEL DEFINITION
# ==================================================
class CNN_BiLSTM(nn.Module):
    def __init__(self, num_features, num_classes):
        super().__init__()

        self.conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(128)

        self.bilstm = nn.LSTM(
            input_size=128,
            hidden_size=64,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3
        )

        self.fc1 = nn.Linear(128, 128)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = x.permute(0, 2, 1)
        x, _ = self.bilstm(x)
        x = x[:, -1, :]
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)

# ==================================================
# LOAD MODEL
# ==================================================
model = CNN_BiLSTM(NUM_FEATURES, len(label_map))
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()

# ==================================================
# FASTAPI APP
# ==================================================
app = FastAPI(title="Cyber Threat Detection API")

# ==================================================
# INPUT SCHEMA (SAFE)
# ==================================================
class InputData(BaseModel):
    features: dict[str, float]

# ==================================================
# ROUTES
# ==================================================
@app.get("/")
def home():
    return {"status": "API running correctly"}

@app.post("/predict")
def predict(data: InputData):

    # Check missing features
    missing = [f for f in FEATURE_ORDER if f not in data.features]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing features: {missing}"
        )

    # Enforce correct order
    ordered_features = [data.features[f] for f in FEATURE_ORDER]
    features_np = np.array(ordered_features).reshape(1, -1)

    # Scale
    features_scaled = scaler.transform(features_np)

    # Tensor
    tensor = torch.tensor(features_scaled, dtype=torch.float32)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()

    return {
        "predicted_class_index": pred_idx,
        "predicted_label": label_map[pred_idx],
        "confidence": float(probs[0][pred_idx])
    }
