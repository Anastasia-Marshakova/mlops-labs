"""Optional MLflow tracking shared by train and evaluate."""

import os
from pathlib import Path

RUN_ID_FILE = Path("reports/run_id.txt")
MODEL_URI_FILE = Path("reports/model_uri.txt")


def enabled():
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


def log_training(model, example, params):
    if not enabled():
        return
    import cloudpickle
    import mlflow
    import pandas
    import sklearn
    from mlflow.models import infer_signature

    mlflow.set_experiment(params["mlflow"]["experiment"])
    with mlflow.start_run() as run:
        mlflow.log_params(params["train"])
        mlflow.log_params({f"data.{k}": v for k, v in params["data"].items()})
        import subprocess

        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True)
        mlflow.set_tag("git_commit", commit.strip())
        mlflow.log_artifact("params.yaml")
        mlflow.log_artifact("data/raw/covertype.csv.dvc", "data_version")
        requirements = [
            f"scikit-learn=={sklearn.__version__}",
            f"pandas=={pandas.__version__}",
            f"cloudpickle=={cloudpickle.__version__}",
        ]
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=infer_signature(example, model.predict(example)),
            input_example=example.head(3),
            serialization_format="cloudpickle",
            pip_requirements=requirements,
        )
        RUN_ID_FILE.parent.mkdir(parents=True, exist_ok=True)
        RUN_ID_FILE.write_text(run.info.run_id, encoding="utf-8")
        MODEL_URI_FILE.write_text(info.model_uri, encoding="utf-8")


def log_metrics(metrics):
    if not enabled():
        return
    import mlflow

    run_id = RUN_ID_FILE.read_text(encoding="utf-8").strip()
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(metrics)
        mlflow.log_artifact("reports/metrics.json")
