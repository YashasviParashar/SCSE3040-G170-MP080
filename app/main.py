import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    storage_days: int = Field(le=350)
    temp_set_c: float
    humidity_pct: float
    power_cuts_hours: float
    bag_weight_kg: float = Field(ge=20)
    door_openings_per_day: float
    crop: str
    chamber: str


class PredictionLogFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({"event": record.getMessage(), "prediction": record.prediction})


logger = logging.getLogger("mp080.predictions")
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(PredictionLogFormatter())
logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(__file__).resolve().parents[1] / "models" / "model.joblib"
    app.state.model = joblib.load(model_path)
    yield


app = FastAPI(title="MP080 Cold Storage Spoilage", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(lot: PredictionRequest, request: Request) -> dict[str, float]:
    features = pd.DataFrame([lot.model_dump()])
    prediction = float(request.app.state.model.predict(features)[0])
    logger.info("prediction", extra={"prediction": prediction})
    return {"prediction": prediction}
