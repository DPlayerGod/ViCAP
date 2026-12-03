from __future__ import annotations

from vicap.config import P1_LABELS
from vicap.tools.superset_setup import (
    FILTERS,
    VIEW_COLUMNS,
    dashboard_spec,
    json_metadata,
    position_json,
    profile_labels,
    views_sql,
)


def test_profile_labels_are_p1_order_without_others() -> None:
    labels = profile_labels()
    assert len(labels) == 19 and "Others" not in labels
    assert labels == [lb for lb in P1_LABELS if lb != "Others"]


def test_views_read_final_and_unnest_19_labels() -> None:
    sql = views_sql("vicap", profile_labels())
    assert set(sql) == set(VIEW_COLUMNS)
    for name, body in sql.items():
        assert "FINAL" in body, name
    assert "'Beauty_Review', 'Beauty_Tutorial'" in sql["v_creator_labels"]
    assert "'Others'" not in sql["v_creator_labels"]


def test_dashboard_layout_and_filters_cover_every_chart() -> None:
    spec = dashboard_spec()
    keys = [c.key for c in spec.charts]
    assert len(keys) == len(set(keys))
    ids = {k: i for i, k in enumerate(keys, 1)}
    datasets = {v: i for i, v in enumerate(VIEW_COLUMNS, 100)}

    pos = position_json(spec, ids, "t")
    assert all(sum(c.width for c in row) <= 12 for row in spec.rows)
    assert {pos[f"CHART-{k}"]["meta"]["chartId"] for k in keys} == set(ids.values())

    meta = json_metadata(spec, ids, datasets)
    assert len(meta["native_filter_configuration"]) == len(FILTERS)
    for f in meta["native_filter_configuration"]:
        # mỗi chart hoặc trong phạm vi, hoặc bị loại (dataset không có cột lọc) — không chart nào bị lọc sai cột
        assert sorted(f["chartsInScope"] + f["scope"]["excluded"]) == sorted(ids.values())
    username = meta["native_filter_configuration"][0]
    assert username["scope"]["excluded"] == []
