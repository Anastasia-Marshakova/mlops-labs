"""Check feature alignment and actual class predictions."""

import pytest
from pandera.errors import SchemaErrors

from src.predict import predict_records, prepare_features


def test_input_matches_model_feature_order(raw_input, params, model_bundle):
    _, columns = model_bundle
    reordered = raw_input[list(reversed(raw_input.columns))]
    built = prepare_features(reordered, params, columns)
    assert built.equals(raw_input[columns])


def test_missing_feature_is_rejected(raw_input, params, model_bundle):
    _, columns = model_bundle
    with pytest.raises(SchemaErrors):
        prepare_features(raw_input.drop(columns="Elevation"), params, columns)


def test_predicts_one_class_per_row(raw_frame, params, model_bundle):
    assert predict_records(raw_frame, params, *model_bundle) == [2, 2]
