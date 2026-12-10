"""FastAPI health and prediction endpoints."""

from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from pandera.errors import SchemaErrors
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt

from src.predict import MODEL_FILE, align_features, build_input, load_local
from src.utils import load_params

app = FastAPI(title="Covertype", version="1.0")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    records: list[dict[str, StrictInt | StrictFloat]] = Field(min_length=1)


class PredictResponse(BaseModel):
    predictions: list[int]
    model_version: str


@lru_cache(maxsize=1)
def get_model():
    return load_local()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    params = load_params()
    target = params["data"]["target"]
    if any(target in record for record in request.records):
        raise HTTPException(422, f"Не передавай целевую колонку {target}")
    frame = pd.DataFrame(request.records)
    try:
        built = build_input(frame, params)
    except SchemaErrors as error:
        message = error.failure_cases[["column", "check"]].head(10).to_dict("records")
        raise HTTPException(422, str(message)) from error

    try:
        model, features = get_model()
    except FileNotFoundError as error:
        raise HTTPException(503, "Модель ещё не подготовлена") from error
    prepared = align_features(built, features)
    return PredictResponse(
        predictions=[int(value) for value in model.predict(prepared)],
        model_version=MODEL_FILE.as_posix(),
    )
