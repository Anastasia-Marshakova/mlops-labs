"""Frozen spatial batches from Covertype; disjoint from the original zone."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split

from src.utils import load_params, save_csv

DIRECTORY = Path("data/stream")


def split_stream(frame, config, target):
    unique = frame.drop_duplicates(subset=frame.columns.drop(target))
    pool = unique.sample(frac=1, random_state=config["seed"]).iloc[
        : sum(config[k] for k in ("monitor_rows", "holdout_rows", "update_rows"))
    ]
    if len(pool) != sum(
        config[k] for k in ("monitor_rows", "holdout_rows", "update_rows")
    ):
        raise ValueError("Insufficient unique observations in the requested zone")
    rest, holdout = train_test_split(
        pool,
        test_size=config["holdout_rows"],
        stratify=pool[target],
        random_state=config["seed"],
    )
    update, current = train_test_split(
        rest,
        test_size=config["monitor_rows"],
        stratify=rest[target],
        random_state=config["seed"],
    )
    return current, holdout, update


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extend-training", action="store_true")
    args = parser.parse_args()
    params = load_params()
    config = params["stream"]
    dataset = fetch_covtype(data_home=params["ingest"]["cache_dir"], as_frame=True)
    target = params["data"]["target"]
    zone = dataset.frame.loc[dataset.frame[config["zone"]].eq(1)]
    current, holdout, update = split_stream(zone, config, target)
    save_csv(current, DIRECTORY / "current.csv")
    save_csv(holdout, DIRECTORY / "holdout.csv")
    if args.extend_training:
        path = params["ingest"]["raw"]
        base = pd.read_csv(path)
        # Rebuild the spatial extension on every run, without duplicating rows.
        base = base.loc[base[config["zone"]].eq(0)]
        save_csv(pd.concat([base, update], ignore_index=True), path)


if __name__ == "__main__":
    main()
