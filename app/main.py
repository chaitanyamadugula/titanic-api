from contextlib import asynccontextmanager
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI

from app.schemas import PassengerIn, PredictionOut

MODEL_PATH = Path("models/titanic_v1.joblib")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(title="Titanic Survival API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOut)
def predict(p: PassengerIn) -> PredictionOut:
    X = pd.DataFrame([p.model_dump()])
    prob = float(app.state.model.predict_proba(X)[0, 1])
    return PredictionOut(survived=int(prob >= 0.5), probability=round(prob, 4))