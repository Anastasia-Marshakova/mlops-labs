"""Compare immutable registry versions on a fixed spatial holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.metrics import accuracy_score, f1_score

from src.predict import prepare_features
from src.utils import load_params

DECISION = Path("reports/lr4_release.json")


def evaluate(model, frame, params):
    features = prepare_features(frame, params, model.feature_names_in_)
    predicted = model.predict(features)
    target = frame[params["data"]["target"]]
    return {
        "accuracy": float(accuracy_score(target, predicted)),
        "f1_macro": float(
            f1_score(target, predicted, average="macro", zero_division=0)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    params = load_params()
    name = params["mlflow"]["model_name"]
    client = MlflowClient()
    if args.apply:
        decision = json.loads(DECISION.read_text())
        aliases = client.get_registered_model(name).aliases
        if str(aliases["challenger"]) != decision["challenger"]["version"]:
            raise RuntimeError("Challenger changed since evaluation")
        if str(aliases["champion"]) != decision["champion"]["version"]:
            if decision["promote"] and str(aliases["champion"]) == str(
                aliases["challenger"]
            ):
                return
            raise RuntimeError("Champion changed since evaluation")
        if decision["promote"]:
            client.set_registered_model_alias(name, "champion", aliases["challenger"])
        return
    path = Path("data/stream/holdout.csv")
    frame = pd.read_csv(path)
    decision = {
        "rows": len(frame),
        "holdout_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    for alias in ("champion", "challenger"):
        version = str(client.get_model_version_by_alias(name, alias).version)
        model = mlflow.sklearn.load_model(f"models:/{name}/{version}")
        decision[alias] = {"version": version, **evaluate(model, frame, params)}
    decision["promote"] = (
        decision["challenger"]["f1_macro"] > decision["champion"]["f1_macro"]
    )
    DECISION.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(DECISION.read_text())


if __name__ == "__main__":
    main()
