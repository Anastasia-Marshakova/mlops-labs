"""Acceptance and rejection rules are tested against the real schema."""

import numpy as np
import pytest
from pandera.errors import SchemaErrors

from src.schema import TARGET, validate_raw


def test_schema_preserves_good_data(raw_frame):
    assert validate_raw(raw_frame).equals(raw_frame)


def test_schema_reports_errors_in_both_rows(raw_frame):
    raw_frame.loc[0, "Aspect"] = 361
    raw_frame.loc[1, TARGET] = 9
    with pytest.raises(SchemaErrors) as error:
        validate_raw(raw_frame)
    failures = error.value.failure_cases
    assert {("Aspect", 0), (TARGET, 1)} <= set(
        zip(failures["column"], failures["index"], strict=True)
    )


@pytest.mark.parametrize(
    ("column", "bad"),
    [("Elevation", np.nan), ("Slope", np.inf), ("Soil_Type_1", 2)],
)
def test_schema_rejects_invalid_values(raw_frame, column, bad):
    raw_frame.loc[0, column] = bad
    with pytest.raises(SchemaErrors) as error:
        validate_raw(raw_frame)
    assert column in error.value.failure_cases["column"].tolist()


def test_schema_rejects_text_number(raw_frame):
    raw_frame["Elevation"] = ["2400", "2500"]
    with pytest.raises(SchemaErrors):
        validate_raw(raw_frame)


def test_schema_requires_class_column(raw_frame):
    with pytest.raises(SchemaErrors) as error:
        validate_raw(raw_frame.drop(columns=TARGET))
    assert TARGET in error.value.failure_cases["failure_case"].tolist()
