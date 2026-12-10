"""Batch prediction for Covertype CSV files."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.featurize import build
from src.schema import validate_features
from src.utils import load_params, save_csv

MODEL_FILE = Path("models/model.joblib")


def load_local(path=MODEL_FILE):
    bundle = joblib.load(path)
    return bundle["model"], bundle["features"]


def load_from_registry(name, alias):
    import mlflow

    model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    return model, list(model.feature_names_in_)


def build_input(frame, params):
    target = params["data"]["target"]
    raw = validate_features(frame.drop(columns=[target], errors="ignore"))
    return build(raw, target=target, drop=params["featurize"]["drop"])


def align_features(frame, features):
    if missing := set(features).difference(frame.columns):
        raise ValueError(
            f"Вход не содержит признаки модели: {', '.join(sorted(missing))}"
        )
    return frame[list(features)]


def prepare_features(frame, params, features):
    return align_features(build_input(frame, params), features)


def predict_records(frame, params, model, features):
    return [
        int(value) for value in model.predict(prepare_features(frame, params, features))
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=MODEL_FILE)
    parser.add_argument("--from-registry", metavar="ALIAS")
    args = parser.parse_args()
    params = load_params()
    if args.from_registry:
        model, features = load_from_registry(
            params["mlflow"]["model_name"], args.from_registry
        )
    else:
        model, features = load_local(args.model)
    raw = pd.read_csv(args.input)
    predictions = predict_records(raw, params, model, features)
    save_csv(pd.DataFrame({"prediction": predictions}), args.output)
    print(f"Сохранено прогнозов: {len(predictions)}")


if __name__ == "__main__":
    main()
