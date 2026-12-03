from __future__ import annotations

from pyiceberg.expressions import In, Or

from vicap.tools.purge import exclusive_batches, table_filter


def test_exclusive_batches_keeps_batches_with_other_creators() -> None:
    rows = [
        {"batch_id": "b1", "username": "a"},
        {"batch_id": "b1", "username": "b"},
        {"batch_id": "b2", "username": "a"},
        {"batch_id": "b3", "username": "a"},
        {"batch_id": "b3", "username": "x"},
    ]
    assert exclusive_batches(rows, {"a", "b"}) == ["b1", "b2"]
    assert exclusive_batches([], {"a"}) == []


def test_table_filter_uses_only_existing_columns() -> None:
    assert table_filter({"video_id"}, ["a"], ["1"]) == In("video_id", ["1"])
    assert table_filter({"username", "n_videos"}, ["a"], ["1"]) == In("username", ["a"])
    assert table_filter({"video_id", "username"}, ["a"], ["1"]) == Or(In("video_id", ["1"]), In("username", ["a"]))
    assert table_filter({"batch_id", "check_name"}, ["a"], ["1"], ["b1"]) is None
    assert table_filter({"batch_id", "check_name"}, ["a"], ["1"], ["b1"], by_batch=True) == In("batch_id", ["b1"])
    assert table_filter({"video_id"}, ["a"], []) is None
