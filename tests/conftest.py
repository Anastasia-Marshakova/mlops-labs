"""Small representative Covertype fixtures, without network or DVC."""

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.schema import FEATURE_COLUMNS, TARGET, WILDERNESS


@pytest.fixture
def raw_frame():
    first = dict.fromkeys(FEATURE_COLUMNS, 0.0)
    first.update(
        Elevation=2400.0,
        Aspect=120.0,
        Slope=20.0,
        Vertical_Distance_To_Hydrology=-12.0,
        Hillshade_Noon=180.0,
        Wilderness_Area_0=1.0,
        Soil_Type_3=1.0,
        Cover_Type=2,
    )
    return pd.DataFrame([first, {**first, "Aspect": 360.0, TARGET: 3}])


@pytest.fixture
def raw_input(raw_frame):
    return raw_frame.drop(columns=TARGET)


@pytest.fixture
def params():
    return {"data": {"target": TARGET}, "featurize": {"drop": list(WILDERNESS)}}


@pytest.fixture
def model_bundle(raw_input):
    columns = [column for column in FEATURE_COLUMNS if column not in WILDERNESS]
    model = DummyClassifier(strategy="constant", constant=2)
    model.fit(raw_input[columns], [2, 3])
    return model, columns
