"""Register candidates and promote only by the configured metric."""

import argparse
import math
from pathlib import Path

from src.utils import load_params


def metric(client, version, key):
    value = client.get_run(version.run_id).data.metrics.get(key)
    if value is None or not math.isfinite(value):
        raise ValueError(f"Missing or non-finite metric: {key}")
    return value


def promote(client, name, key):
    aliases = client.get_registered_model(name).aliases
    if "challenger" not in aliases:
        raise ValueError("Alias challenger is not assigned")
    challenger = client.get_model_version(name, aliases["challenger"])
    new_score = metric(client, challenger, key)
    champion = (
        client.get_model_version(name, aliases["champion"])
        if "champion" in aliases
        else None
    )
    if champion is None or new_score > metric(client, champion, key):
        client.set_registered_model_alias(name, "champion", challenger.version)
        print(f"champion -> version {challenger.version}; {key}={new_score}")
        return True
    print("Champion retained: challenger did not improve the metric")
    return False


def main():
    import mlflow
    from mlflow import MlflowClient

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["register", "promote"])
    args = parser.parse_args()
    config = load_params()["mlflow"]
    name = config["model_name"]
    client = MlflowClient()
    if args.action == "register":
        uri = Path("reports/model_uri.txt").read_text(encoding="utf-8").strip()
        version = mlflow.register_model(uri, name)
        client.set_registered_model_alias(name, "challenger", version.version)
        print(f"challenger -> version {version.version}")
    else:
        promote(client, name, config["primary_metric"])


if __name__ == "__main__":
    main()
