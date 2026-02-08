from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib

# --------------------------------------------------
# CONFIG
# --------------------------------------------------
MODEL_PATH = "cnn_bilstm_cicids2018_best.pth"
SCALER_PATH = "minmax_scaler.pkl"
LABEL_MAP_PATH = "label_mapping.csv"

NUM_FEATURES = 78   # Adjust if your feature count changes
DEVICE = torch.device("cpu")

# --------------------------------------------------
# LOAD SCALER
# --------------------------------------------------
try:
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    raise RuntimeError(f"Failed to load scaler: {e}")

# --------------------------------------------------
# LOAD LABEL MAPPING (CSV WITHOUT HEADERS)
# Format:
# LabelName , EncodedValue
# --------------------------------------------------
try:
    label_df = pd.read_csv(LABEL_MAP_PATH, header=None)
    label_map = dict(zip(label_df[1], label_df[0]))
except Exception as e:
    raise RuntimeError(f"Failed to load label mapping: {e}")

# --------------------------------------------------
# MODEL ARCHITECTURE
# --------------------------------------------------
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
        x = self.fc2(x)

        return x

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------
num_classes = len(label_map)

try:
    model = CNN_BiLSTM(NUM_FEATURES, num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
except Exception as e:
    raise RuntimeError(f"Failed to load model: {e}")

# --------------------------------------------------
# FASTAPI INITIALIZATION
# --------------------------------------------------
app = FastAPI(title="DDoS Detection API")

# --------------------------------------------------
# INPUT SCHEMA
# --------------------------------------------------
class InputData(BaseModel):
    features: list[float]

# --------------------------------------------------
# ROUTES
# --------------------------------------------------
@app.get("/")
def home():
    return {"status": "DDoS Detection API Running"}

# --------------------------------------------------
# PREDICTION ENDPOINT
# --------------------------------------------------
@app.post("/predict")
def predict(data: InputData):

    try:
        # Validate feature length
        if len(data.features) != NUM_FEATURES:
            raise HTTPException(
                status_code=400,
                detail=f"Expected {NUM_FEATURES} features but got {len(data.features)}"
            )

        # Convert input
        features = np.array(data.features).reshape(1, -1)

        # Scaling
        features_scaled = scaler.transform(features)

        # Convert to tensor
        tensor_data = torch.tensor(features_scaled, dtype=torch.float32)

        # Prediction
        with torch.no_grad():
            output = model(tensor_data)
            probabilities = torch.softmax(output, dim=1)
            pred_class = torch.argmax(probabilities, dim=1).item()

        return {
            "predicted_class_index": pred_class,
            "predicted_label": label_map[pred_class],
            "confidence": float(probabilities[0][pred_class])
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))