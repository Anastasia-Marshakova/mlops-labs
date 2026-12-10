"""Pandera schemas for the raw Covertype input."""

import numpy as np
import pandas as pd
import pandera.pandas as pa

TARGET = "Cover_Type"
WILDERNESS = tuple(f"Wilderness_Area_{i}" for i in range(4))
SOILS = tuple(f"Soil_Type_{i}" for i in range(40))
RANGES = {
    "Elevation": (1, None),
    "Aspect": (0, 360),
    "Slope": (0, 90),
    "Horizontal_Distance_To_Hydrology": (0, None),
    "Vertical_Distance_To_Hydrology": (None, None),
    "Horizontal_Distance_To_Roadways": (0, None),
    "Hillshade_9am": (0, 255),
    "Hillshade_Noon": (0, 255),
    "Hillshade_3pm": (0, 255),
    "Horizontal_Distance_To_Fire_Points": (0, None),
}
FEATURE_COLUMNS = (*RANGES, *WILDERNESS, *SOILS)


def _finite(values: pd.Series) -> pd.Series:
    # Training CSVs can represent whole-number features as ints or floats.
    if values.dtype.kind not in "iuf":
        return pd.Series(False, index=values.index)
    return np.isfinite(values)


def _numeric_column(low, high):
    checks = [pa.Check(_finite, name="finite_number")]
    if low is not None:
        checks.append(pa.Check.ge(low))
    if high is not None:
        checks.append(pa.Check.le(high))
    return pa.Column(checks=checks, nullable=False)


def _make_schema(include_target):
    columns = {name: _numeric_column(*bounds) for name, bounds in RANGES.items()}
    for name in (*WILDERNESS, *SOILS):
        columns[name] = pa.Column(
            checks=[pa.Check(_finite, name="finite_number"), pa.Check.isin([0, 1])]
        )
    if include_target:
        columns[TARGET] = pa.Column(
            checks=[pa.Check(_finite, name="finite_number"), pa.Check.isin(range(1, 8))]
        )
    return pa.DataFrameSchema(
        columns,
        checks=pa.Check(lambda data: not data.empty, name="nonempty"),
        strict=True,
        unique_column_names=True,
    )


RAW_SCHEMA = _make_schema(include_target=True)
INPUT_SCHEMA = _make_schema(include_target=False)


def validate_raw(frame):
    return RAW_SCHEMA.validate(frame, lazy=True)


def validate_features(frame):
    return INPUT_SCHEMA.validate(frame, lazy=True)
