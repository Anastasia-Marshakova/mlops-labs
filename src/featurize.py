"""Shared feature transformation for training, CLI and API."""

import pandas as pd

from src.utils import load_params, save_csv


def build(frame, *, target, drop):
    if target in drop:
        raise ValueError("Нельзя удалять целевую переменную на этапе обучения")
    result = frame.drop(columns=list(drop))
    columns = [column for column in result.columns if column != target]
    if target in result.columns:
        columns.append(target)
    return result[columns]


def main():
    params = load_params()
    target = params["data"]["target"]
    for part in ("train", "test"):
        frame = pd.read_csv(f"data/processed/{part}.csv")
        result = build(frame, target=target, drop=params["featurize"]["drop"])
        save_csv(result, f"data/features/{part}.csv")
        print(f"{part}: {len(result)} строк, {result.shape[1] - 1} признаков")


if __name__ == "__main__":
    main()
