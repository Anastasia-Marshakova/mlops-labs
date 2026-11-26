"""Обучение классификатора Covertype."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from src import tracking
from src.utils import load_params


def main():
    params = load_params()
    config = params["train"]
    target = params["data"]["target"]

    if config["model"] not in ("random_forest", "decision_tree"):
        raise ValueError(f"Неизвестная модель: {config['model']}")

    frame = pd.read_csv("data/features/train.csv")
    x_train = frame.drop(columns=[target])
    y_train = frame[target]

    common = {
        "max_depth": config["max_depth"],
        "min_samples_leaf": int(config["min_samples_leaf"]),
        "random_state": int(config["seed"]),
    }
    if config["model"] == "random_forest":
        model = RandomForestClassifier(
            **common,
            n_estimators=int(config["n_estimators"]),
            n_jobs=int(config["n_jobs"]),
        )
    else:
        model = DecisionTreeClassifier(**common)
    model.fit(x_train, y_train)
    tracking.log_training(model, x_train.head(50), params)

    output = Path("models/model.joblib")
    output.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "features": list(x_train.columns),
        },
        output,
    )

    print(f"Модель обучена на {len(frame)} строках")
    print(f"Сохранена: {output}")


if __name__ == "__main__":
    main()
