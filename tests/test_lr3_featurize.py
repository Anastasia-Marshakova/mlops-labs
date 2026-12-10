"""Training and inference share the same column transformation."""

import pytest

from src.featurize import build
from src.schema import TARGET, WILDERNESS


def test_training_features_drop_area_and_keep_target_last(raw_frame):
    built = build(raw_frame, target=TARGET, drop=WILDERNESS)
    assert not set(WILDERNESS) & set(built.columns)
    assert built.shape == (2, 51)
    assert built.columns[-1] == TARGET


def test_feature_builder_accepts_unlabelled_input(raw_input):
    built = build(raw_input, target=TARGET, drop=WILDERNESS)
    assert list(built.columns) == [
        name for name in raw_input.columns if name not in WILDERNESS
    ]


def test_target_cannot_be_configured_as_a_dropped_column(raw_frame):
    with pytest.raises(ValueError, match="целевую"):
        build(raw_frame, target=TARGET, drop=[*WILDERNESS, TARGET])
