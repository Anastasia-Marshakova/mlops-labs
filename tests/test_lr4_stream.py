"""The fixed release holdout must remain disjoint and reproducible."""

import pandas as pd

from src.stream import split_stream


def test_disjoint_reproducible_batches_with_duplicates():
    rows = pd.DataFrame({"elevation": range(100), "target": [1, 2] * 50})
    rows = pd.concat([rows, rows.iloc[:10]], ignore_index=True)
    config = {"monitor_rows": 20, "holdout_rows": 20, "update_rows": 50, "seed": 104}
    batches = split_stream(rows, config, "target")
    repeated = split_stream(rows, config, "target")
    assert [len(frame) for frame in batches] == [20, 20, 50]
    assert pd.concat(batches)["elevation"].is_unique
    for first, second in zip(batches, repeated, strict=True):
        pd.testing.assert_frame_equal(first, second)
