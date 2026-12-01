from contextlib import asynccontextmanager
from typing import Literal

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from model_pipeline import load_model

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

# Ordre des features utilisé à l'entraînement (à vérifier avec l'étape 2.1)
FEATURE_ORDER = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
GENDER_MAP = {"Female": 0, "Male": 1}

ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle et le scaler une seule fois, au démarrage."""
    ml["model"] = load_model(MODEL_PATH)
    ml["scaler"] = joblib.load(SCALER_PATH)
    print(f"Model loaded from {MODEL_PATH}")
    yield
    ml.clear()


app = FastAPI(title="API de prédiction du churn", lifespan=lifespan)


class ChurnFeatures(BaseModel):
    """Une feature par colonne du modèle, avec des bornes réalistes."""

    CreditScore: int = Field(ge=300, le=900, description="Score de crédit")
    Gender: Literal["Female", "Male"] = Field(description="Genre du client")
    Age: int = Field(ge=18, le=100, description="Âge en années")
    Tenure: int = Field(ge=0, le=10, description="Ancienneté en années")
    Balance: float = Field(ge=0, description="Solde du compte")
    NumOfProducts: int = Field(ge=1, le=4, description="Nombre de produits")
    HasCrCard: int = Field(ge=0, le=1, description="1 si carte de crédit")
    IsActiveMember: int = Field(ge=0, le=1, description="1 si membre actif")
    EstimatedSalary: float = Field(ge=0, description="Salaire estimé")


@app.get("/health")
def health():
    """Indique si le service tourne et si le modèle est chargé."""
    return {"status": "ok", "model_loaded": "model" in ml}


@app.post("/predict")
def predict(features: ChurnFeatures):
    """Effectue une prédiction à partir des caractéristiques d'un client.

    Retourne {"prediction": 0 ou 1} (1 = départ probable du client).
    """
    if "model" not in ml:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    try:
        row = features.model_dump()
        row["Gender"] = GENDER_MAP[row["Gender"]]
        X = np.array([[row[name] for name in FEATURE_ORDER]], dtype=float)
        X = ml["scaler"].transform(X)
        prediction = ml["model"].predict(X)
        return {"prediction": int(prediction[0])}
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Erreur pendant la prédiction : {exc}"
        ) from exc
