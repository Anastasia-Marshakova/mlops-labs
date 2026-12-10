"""Validate data before deduplication and stratified splitting."""

import pandas as pd
from pandera.errors import SchemaErrors
from sklearn.model_selection import train_test_split

from src.schema import validate_raw
from src.utils import load_params, save_csv


def main():
    params = load_params()
    config = params["data"]
    frame = pd.read_csv(params["ingest"]["raw"])
    try:
        frame = validate_raw(frame)
    except SchemaErrors as error:
        print(error.failure_cases.head(25).to_string(index=False), flush=True)
        raise

    before = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    print(f"Удалено полных дубликатов: {before - len(frame)}")
    train, test = train_test_split(
        frame,
        test_size=float(config["test_size"]),
        random_state=int(config["split_seed"]),
        stratify=frame[config["target"]],
    )
    save_csv(train, "data/processed/train.csv")
    save_csv(test, "data/processed/test.csv")
    print(f"Обучающая выборка: {len(train)} строк")
    print(f"Тестовая выборка: {len(test)} строк")


if __name__ == "__main__":
    main()
