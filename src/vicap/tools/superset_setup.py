"""Dựng dashboard Superset bằng code (TODO "Dashboard"): view ClickHouse → kết nối → dataset → chart → dashboard.

Chạy lại bao nhiêu lần cũng được: view dùng ``CREATE OR REPLACE``, đối tượng Superset tìm theo tên rồi cập nhật
thay vì tạo mới. Chạy trên host (``.env`` có ``CLICKHOUSE_*``, ``SUPERSET_ADMIN_PASSWORD``), cần
``make up-serving``::

    make superset-setup        # = uv run python -m vicap.tools.superset_setup

View ClickHouse (đọc ``FINAL`` nên không thấy dòng trùng chưa gộp; dùng lại được cho FastAPI):

- ``v_creators``: hồ sơ hiện tại, một dòng / creator.
- ``v_creator_labels`` / ``v_creator_history``: hồ sơ hiện tại / lịch sử, tách ``label_ratios`` thành một dòng
  mỗi nhãn (19 nhãn, bỏ Others, thứ tự như ``ModelConfig.labels``).
- ``v_videos``: dự đoán mỗi video (nhãn nối thành chuỗi, xác suất cao nhất).
- ``v_video_labels``: một dòng mỗi (video, nhãn được gán).

Superset nối ClickHouse qua hostname ``clickhouse`` trong network Docker, không qua ``localhost``.
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

from vicap.config import ClickHouseConfig, ModelConfig

DATABASE_NAME = "ViCAP ClickHouse"
DASHBOARD_TITLE = "ViCAP — Hồ sơ creator"
DASHBOARD_SLUG = "vicap"
SUPERSET_CH_HOST = "clickhouse"  # tên service trong lakehouse_network


def profile_labels(model: ModelConfig | None = None) -> list[str]:
    model = model or ModelConfig()
    return [lb for lb in model.labels if lb not in model.profile_exclude]


def views_sql(db: str, labels: Sequence[str]) -> dict[str, str]:
    arr = "[" + ", ".join(f"'{lb}'" for lb in labels) + "]"
    prof = "username, n_videos, ifNull(main_label, '(chưa đủ)') AS main_label, confidence"
    return {
        "v_creators": f"""
            SELECT {prof}, batch_id, updated_at
            FROM {db}.creator_profiles FINAL""",
        "v_creator_labels": f"""
            SELECT {prof}, label, ratio
            FROM {db}.creator_profiles FINAL
            ARRAY JOIN label_ratios AS ratio, {arr} AS label""",
        "v_creator_history": f"""
            SELECT snapshot_date, {prof}, label, ratio
            FROM {db}.creator_profile_history FINAL
            ARRAY JOIN label_ratios AS ratio, {arr} AS label""",
        "v_videos": f"""
            SELECT video_id, username, arrayStringConcat(labels, ', ') AS labels, arrayMax(probs) AS max_prob,
                   concat('https://www.tiktok.com/@', username, '/video/', video_id) AS url,
                   batch_id, predicted_at
            FROM {db}.video_predictions FINAL""",
        "v_video_labels": f"""
            SELECT video_id, username, label, predicted_at
            FROM {db}.video_predictions FINAL
            ARRAY JOIN labels AS label""",
    }


def create_views(client: Any, db: str, labels: Sequence[str]) -> None:
    for name, sql in views_sql(db, labels).items():
        client.command(f"CREATE OR REPLACE VIEW {db}.{name} AS {sql}")


# ───────────────────────────── chart ─────────────────────────────

def _avg(column: str, label: str) -> dict[str, Any]:
    return {"expressionType": "SIMPLE", "column": {"column_name": column}, "aggregate": "AVG", "label": label}


def _count(label: str) -> dict[str, Any]:
    return {"expressionType": "SQL", "sqlExpression": "COUNT(*)", "label": label}


@dataclass
class ChartSpec:
    key: str
    name: str
    dataset: str  # tên view
    viz_type: str
    params: dict[str, Any]
    width: int
    height: int = 50


@dataclass
class DashboardSpec:
    rows: list[list[ChartSpec]] = field(default_factory=list)

    @property
    def charts(self) -> list[ChartSpec]:
        return [c for row in self.rows for c in row]


def dashboard_spec() -> DashboardSpec:
    n_creators = ChartSpec("n_creators", "Số creator", "v_creators", "big_number_total",
                           {"metric": _count("creator"), "subheader": "creator có hồ sơ"}, 3, 25)
    n_videos = ChartSpec("n_videos", "Số video đã phân loại", "v_videos", "big_number_total",
                         {"metric": _count("video"), "subheader": "video có dự đoán"}, 3, 25)
    main_pie = ChartSpec("main_pie", "Nhóm nội dung chính của creator", "v_creators", "pie",
                         {"groupby": ["main_label"], "metric": _count("creator"), "show_legend": True,
                          "show_labels": True, "label_type": "key_value", "row_limit": 100}, 6, 50)
    video_bar = ChartSpec("video_bar", "Phân bố nhãn video", "v_video_labels", "echarts_timeseries_bar",
                          {"x_axis": "label", "metrics": [_count("video")], "groupby": [],
                           "orientation": "horizontal", "x_axis_sort": "video", "x_axis_sort_asc": True,
                           "row_limit": 100, "show_legend": False}, 6, 50)
    creators = ChartSpec("creators", "Creator (lọc theo nhóm chính, mức tin cậy)", "v_creators", "table",
                         {"query_mode": "raw",
                          "all_columns": ["username", "main_label", "confidence", "n_videos", "updated_at"],
                          "order_by_cols": [json.dumps(["n_videos", False])], "row_limit": 1000,
                          "server_pagination": False, "include_search": True}, 12, 50)
    profile = ChartSpec("profile", "Hồ sơ creator: tỉ lệ nhãn (chọn 1 creator ở bộ lọc)", "v_creator_labels",
                        "echarts_timeseries_bar",
                        {"x_axis": "label", "metrics": [_avg("ratio", "tỉ lệ")], "groupby": [],
                         "orientation": "horizontal", "x_axis_sort": "tỉ lệ", "x_axis_sort_asc": True,
                         "row_limit": 100, "show_legend": False, "y_axis_format": ".0%"}, 6, 60)
    history = ChartSpec("history", "Lịch sử hồ sơ (chọn 1 creator ở bộ lọc)", "v_creator_history",
                        "echarts_timeseries_line",
                        {"x_axis": "snapshot_date", "time_grain_sqla": "P1D", "metrics": [_avg("ratio", "tỉ lệ")],
                         "groupby": ["label"], "row_limit": 10000, "show_legend": True, "markerEnabled": True,
                         "y_axis_format": ".0%", "rich_tooltip": True}, 6, 60)
    videos = ChartSpec("videos", "Video và nhãn dự đoán", "v_videos", "table",
                       {"query_mode": "raw",
                        "all_columns": ["username", "labels", "max_prob", "url", "predicted_at"],
                        "order_by_cols": [json.dumps(["predicted_at", False])], "row_limit": 1000,
                        "server_pagination": False, "include_search": True, "allow_render_html": True}, 12, 60)
    conf = ChartSpec("conf_pie", "Mức tin cậy của hồ sơ", "v_creators", "pie",
                     {"groupby": ["confidence"], "metric": _count("creator"), "show_legend": True,
                      "show_labels": True, "label_type": "key_value", "row_limit": 10}, 6, 25)
    return DashboardSpec([[n_creators, n_videos, conf], [main_pie, video_bar], [creators], [profile, history],
                          [videos]])


# Bộ lọc gốc của dashboard: (id, tên, view nguồn, cột, multi-select). Chỉ áp cho chart có cột đó.
FILTERS: tuple[tuple[str, str, str, str, bool], ...] = (
    ("NATIVE_FILTER-username", "Creator", "v_creators", "username", True),
    ("NATIVE_FILTER-main_label", "Nhóm chính", "v_creators", "main_label", True),
    ("NATIVE_FILTER-confidence", "Mức tin cậy", "v_creators", "confidence", True),
)

VIEW_COLUMNS: dict[str, set[str]] = {
    "v_creators": {"username", "main_label", "confidence"},
    "v_creator_labels": {"username", "main_label", "confidence"},
    "v_creator_history": {"username", "main_label", "confidence"},
    "v_videos": {"username"},
    "v_video_labels": {"username"},
}


def position_json(spec: DashboardSpec, chart_ids: dict[str, int], title: str) -> dict[str, Any]:
    pos: dict[str, Any] = {
        "DASHBOARD_VERSION_KEY": "v2",
        "ROOT_ID": {"type": "ROOT", "id": "ROOT_ID", "children": ["GRID_ID"]},
        "GRID_ID": {"type": "GRID", "id": "GRID_ID", "children": [], "parents": ["ROOT_ID"]},
        "HEADER_ID": {"type": "HEADER", "id": "HEADER_ID", "meta": {"text": title}},
    }
    for i, row in enumerate(spec.rows, 1):
        if sum(c.width for c in row) > 12:
            raise ValueError(f"hàng {i} rộng quá 12 cột")
        row_id = f"ROW-{i}"
        pos["GRID_ID"]["children"].append(row_id)
        pos[row_id] = {"type": "ROW", "id": row_id, "children": [], "parents": ["ROOT_ID", "GRID_ID"],
                       "meta": {"background": "BACKGROUND_TRANSPARENT"}}
        for c in row:
            cid = f"CHART-{c.key}"
            pos[row_id]["children"].append(cid)
            pos[cid] = {"type": "CHART", "id": cid, "children": [], "parents": ["ROOT_ID", "GRID_ID", row_id],
                        "meta": {"chartId": chart_ids[c.key], "width": c.width, "height": c.height,
                                 "sliceName": c.name}}
    return pos


def json_metadata(spec: DashboardSpec, chart_ids: dict[str, int], dataset_ids: dict[str, int]) -> dict[str, Any]:
    filters = []
    for fid, name, view, column, multi in FILTERS:
        in_scope = [chart_ids[c.key] for c in spec.charts if column in VIEW_COLUMNS[c.dataset]]
        excluded = [chart_ids[c.key] for c in spec.charts if column not in VIEW_COLUMNS[c.dataset]]
        filters.append({
            "id": fid, "name": name, "type": "NATIVE_FILTER", "filterType": "filter_select",
            "targets": [{"datasetId": dataset_ids[view], "column": {"name": column}}],
            "controlValues": {"multiSelect": multi, "enableEmptyFilter": False, "defaultToFirstItem": False,
                              "inverseSelection": False, "searchAllOptions": False},
            "defaultDataMask": {"extraFormData": {}, "filterState": {}, "ownState": {}},
            "cascadeParentIds": [], "scope": {"rootPath": ["ROOT_ID"], "excluded": excluded},
            "chartsInScope": in_scope, "tabsInScope": [], "description": "",
        })
    return {"native_filter_configuration": filters, "cross_filters_enabled": True, "refresh_frequency": 0,
            "color_scheme": "supersetColors", "label_colors": {}, "shared_label_colors": [],
            "expanded_slices": {}, "timed_refresh_immune_slices": [], "chart_configuration": {}}


# ───────────────────────────── API ─────────────────────────────

class Superset:
    def __init__(self, url: str, username: str, password: str):
        import requests

        self.url = url.rstrip("/")
        self.s = requests.Session()
        r = self.s.post(f"{self.url}/api/v1/security/login",
                        json={"username": username, "password": password, "provider": "db", "refresh": True})
        r.raise_for_status()
        self.s.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
        csrf = self.s.get(f"{self.url}/api/v1/security/csrf_token/")
        csrf.raise_for_status()
        self.s.headers.update({"X-CSRFToken": csrf.json()["result"], "Referer": self.url})

    def _call(self, method: str, path: str, **kw: Any) -> dict[str, Any]:
        r = self.s.request(method, f"{self.url}/api/v1/{path}", **kw)
        if not r.ok:
            raise RuntimeError(f"{method} {path}: {r.status_code} {r.text[:500]}")
        return r.json() if r.content else {}

    def find(self, resource: str, column: str, value: str) -> dict[str, Any] | None:
        q = f"(filters:!((col:{column},opr:eq,value:'{value}')),page_size:100)"
        rows = self._call("GET", f"{resource}/", params={"q": q}).get("result", [])
        return rows[0] if rows else None

    def upsert(self, resource: str, column: str, value: str, body: dict[str, Any]) -> int:
        found = self.find(resource, column, value)
        if found:
            self._call("PUT", f"{resource}/{found['id']}", json=body)
            return found["id"]
        return self._call("POST", f"{resource}/", json=body)["id"]

    def dataset(self, database_id: int, schema: str, table: str) -> int:
        for row in self._call("GET", "dataset/", params={
                "q": f"(filters:!((col:table_name,opr:eq,value:'{table}')),page_size:100)"}).get("result", []):
            if row.get("schema") == schema and row["database"]["id"] == database_id:
                self._call("PUT", f"dataset/{row['id']}/refresh")
                return row["id"]
        return self._call("POST", "dataset/", json={"database": database_id, "schema": schema,
                                                    "table_name": table})["id"]


def setup(url: str, password: str, *, ch: ClickHouseConfig | None = None, clickhouse: Any = None) -> str:
    ch = ch or ClickHouseConfig()
    if clickhouse is None:
        from vicap.clickhouse.client import get_clickhouse_client

        clickhouse = get_clickhouse_client(ch)
    create_views(clickhouse, ch.database, profile_labels())
    print(f"ClickHouse: {len(views_sql(ch.database, []))} view")

    api = Superset(url, "admin", password)
    uri = (f"clickhousedb://{quote(ch.username, safe='')}:{quote(ch.password, safe='')}"
           f"@{SUPERSET_CH_HOST}:8123/{ch.database}")
    db_id = api.upsert("database", "database_name", DATABASE_NAME,
                       {"database_name": DATABASE_NAME, "sqlalchemy_uri": uri, "expose_in_sqllab": True})
    spec = dashboard_spec()
    ds = {v: api.dataset(db_id, ch.database, v) for v in dict.fromkeys(c.dataset for c in spec.charts)}
    print(f"Superset: database {db_id}, {len(ds)} dataset")

    dash_id = api.upsert("dashboard", "slug", DASHBOARD_SLUG,
                         {"dashboard_title": DASHBOARD_TITLE, "slug": DASHBOARD_SLUG, "published": True})
    charts: dict[str, int] = {}
    for c in spec.charts:
        params = {"viz_type": c.viz_type, "datasource": f"{ds[c.dataset]}__table", "adhoc_filters": [], **c.params}
        charts[c.key] = api.upsert("chart", "slice_name", c.name, {
            "slice_name": c.name, "viz_type": c.viz_type, "datasource_id": ds[c.dataset],
            "datasource_type": "table", "params": json.dumps(params), "dashboards": [dash_id]})
    api._call("PUT", f"dashboard/{dash_id}", json={
        "position_json": json.dumps(position_json(spec, charts, DASHBOARD_TITLE)),
        "json_metadata": json.dumps(json_metadata(spec, charts, ds)),
    })
    link = f"{url.rstrip('/')}/superset/dashboard/{DASHBOARD_SLUG}/"
    print(f"Superset: {len(charts)} chart, dashboard {link}")
    return link


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.getenv("SUPERSET_URL") or
                    f"http://localhost:{os.getenv('SUPERSET_PORT') or 8088}")
    args = ap.parse_args(argv)
    password = os.getenv("SUPERSET_ADMIN_PASSWORD")
    if not password:
        ap.error("thiếu SUPERSET_ADMIN_PASSWORD (xem .env.example)")
    setup(args.url, password)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
