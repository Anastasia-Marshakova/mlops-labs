"""Feature drift, label shift and classification quality on a spatial batch."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import accuracy_score, f1_score

from src.predict import load_from_registry, prepare_features
from src.utils import load_params


def monitor(reference, current, model, params, output):
    features = list(model.feature_names_in_)
    target = params["data"]["target"]
    config = params["monitor"]
    x = prepare_features(current, params, features)
    definition = DataDefinition(numerical_columns=features)
    preset = DataDriftPreset(
        columns=features,
        method="ks",
        threshold=config["p_value"],
        drift_share=config["drift_share_threshold"],
    )
    snapshot = Report([preset]).run(
        Dataset.from_pandas(x, data_definition=definition),
        Dataset.from_pandas(reference[features], data_definition=definition),
    )
    output.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output / "drift.html"))
    metrics = snapshot.dict()["metrics"]
    counts = next(
        m["value"]
        for m in metrics
        if m["metric_name"].startswith("DriftedColumnsCount")
    )
    report = {
        "rows": len(x),
        "features": len(features),
        "drifted": int(counts["count"]),
        "drift_share": float(counts["share"]),
        "thresholds": config,
        "accuracy": None,
        "f1_macro": None,
        "label_total_variation": None,
        "reasons": [],
    }
    if report["drift_share"] > config["drift_share_threshold"]:
        report["reasons"].append(
            f"Дрейф {report['drift_share']:.1%} признаков "
            f"при пороге {config['drift_share_threshold']:.0%}"
        )
    labelled = current.get(target, pd.Series(index=current.index, dtype=float)).notna()
    report["labelled_rows"] = int(labelled.sum())
    if labelled.any():
        y = current.loc[labelled, target]
        pred = model.predict(x.loc[labelled])
        report["accuracy"] = float(accuracy_score(y, pred))
        report["f1_macro"] = float(f1_score(y, pred, average="macro", zero_division=0))
        ref = reference[target].value_counts(normalize=True)
        cur = y.value_counts(normalize=True)
        report["label_total_variation"] = float(
            ref.sub(cur, fill_value=0).abs().sum() / 2
        )
        if report["f1_macro"] < config["min_f1_macro"]:
            report["reasons"].append(
                f"F1 macro {report['f1_macro']:.4f} ниже "
                f"порога {config['min_f1_macro']:.2f}"
            )
    report["status"] = "alert" if report["reasons"] else "ok"
    (output / "drift.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    page = output / "drift.html"
    html = page.read_text(encoding="utf-8")
    quality = (
        f"Accuracy {report['accuracy']:.4f}, F1 macro {report['f1_macro']:.4f}, "
        f"сдвиг долей классов {report['label_total_variation']:.4f}"
        if labelled.any()
        else "Разметка ожидается"
    )
    summary = (
        '<section style="margin:2rem;font:16px sans-serif" lang="ru">'
        f"<h1>Мониторинг Covertype · {report['status']}</h1>"
        f"<p>Дрейф {report['drifted']} из {len(features)} признаков. "
        f"Порог доли признаков {config['drift_share_threshold']:.0%}.</p>"
        f"<p>{quality}. Порог F1 macro {config['min_f1_macro']:.2f}.</p>"
        f"<p>Размечено {report['labelled_rows']} из {len(x)} наблюдений.</p>"
        '<a href="drift.json">Сводка JSON</a></section>'
    )
    html, count = re.subn(r"(<body\b[^>]*>)", r"\1" + summary, html, count=1)
    if count != 1:
        raise ValueError("Missing HTML body in Evidently report")
    page.write_text(html, encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", type=Path, default=Path("data/stream/current.csv"))
    parser.add_argument(
        "--reference", type=Path, default=Path("data/features/train.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    params = load_params()
    model, _ = load_from_registry(params["mlflow"]["model_name"], "champion")
    result = monitor(
        pd.read_csv(args.reference),
        pd.read_csv(args.current),
        model,
        params,
        args.output,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
