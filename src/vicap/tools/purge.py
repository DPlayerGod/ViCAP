"""Xoá hẳn dữ liệu của một số creator khỏi lakehouse: mọi bảng Iceberg, bản sao ClickHouse, file ``raw/`` và
``derived/`` trên MinIO.

Dùng khi một creator không được phép nằm trong dữ liệu (vd. creator của dataset v5 lỡ crawl lúc chạy thử) hoặc
để dọn dữ liệu giả của ``vicap.tools.e2e``. Video cần xoá = video có ``username`` thuộc danh sách trong Bronze /
Silver, cộng ``--video-id`` truyền thêm. ``ops.quality_checks`` của lô chỉ gồm các creator này (và các
``--batch-id`` truyền thêm) cũng bị xoá, vì chỉ số của lô đó không còn đúng.

Chạy trong container Airflow (mặc định chỉ in số dòng sẽ xoá; thêm ``--yes`` để xoá)::

    docker compose exec airflow-scheduler python -m vicap.tools.purge --creator a --creator b
    docker compose exec airflow-scheduler python -m vicap.tools.purge --creator a --creator b --yes
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pyiceberg.expressions import BooleanExpression, In, Or

from vicap.config import ClickHouseConfig, MinioConfig, crawler_minio_config
from vicap.iceberg.reader import read_table
from vicap.iceberg.tables import ALL_TABLES, BRONZE_VIDEOS_RAW, OPS_QUALITY_CHECKS, SILVER_VIDEOS
from vicap.storage import paths
from vicap.storage.objects import s3_filesystem
from vicap.utils.log import setup_logging

CH_TABLES = ("video_predictions", "creator_profiles", "creator_profile_history")


@dataclass
class PurgePlan:
    usernames: list[str]
    video_ids: list[str]
    batch_ids: list[str]  # lô bị xoá ops.quality_checks
    rows: dict[str, int] = field(default_factory=dict)  # bảng Iceberg → số dòng khớp

    def summary(self) -> str:
        tables = ", ".join(f"{k} {v}" for k, v in self.rows.items() if v) or "không có dòng nào"
        return (f"purge: {len(self.usernames)} creator, {len(self.video_ids)} video, "
                f"lô quality_checks {self.batch_ids or '-'}; {tables}")


def exclusive_batches(rows: Iterable[dict[str, Any]], usernames: set[str]) -> list[str]:
    """Lô mà mọi dòng Bronze đều thuộc ``usernames`` (lô có creator khác thì giữ)."""
    users: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        users[r["batch_id"]].add(r["username"])
    return sorted(b for b, us in users.items() if us <= usernames)


def table_filter(columns: set[str], usernames: Sequence[str], video_ids: Sequence[str],
                 batch_ids: Sequence[str] = (), *, by_batch: bool = False) -> BooleanExpression | None:
    conds: list[BooleanExpression] = []
    if "video_id" in columns and video_ids:
        conds.append(In("video_id", list(video_ids)))
    if "username" in columns and usernames:
        conds.append(In("username", list(usernames)))
    if by_batch and batch_ids:
        conds.append(In("batch_id", list(batch_ids)))
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else Or(*conds)


def plan(catalog: Any, usernames: Sequence[str], *, video_ids: Sequence[str] = (),
         batch_ids: Sequence[str] = ()) -> PurgePlan:
    users = list(dict.fromkeys(usernames))
    ids = dict.fromkeys(video_ids)
    bronze_rows: list[dict[str, Any]] = []
    if users:
        for t in (BRONZE_VIDEOS_RAW, SILVER_VIDEOS):
            if catalog.table_exists(t.identifier):
                rows = read_table(catalog.load_table(t.identifier), In("username", users)).select(
                    ["video_id", "username", "batch_id"]).to_pylist()
                ids.update(dict.fromkeys(r["video_id"] for r in rows))
                if t is BRONZE_VIDEOS_RAW:
                    bronze_rows = rows
    batches = list(batch_ids)
    if bronze_rows:
        all_rows = read_table(catalog.load_table(BRONZE_VIDEOS_RAW.identifier),
                              In("batch_id", sorted({r["batch_id"] for r in bronze_rows}))).select(
            ["username", "batch_id"]).to_pylist()
        batches += [b for b in exclusive_batches(all_rows, set(users)) if b not in batches]

    p = PurgePlan(users, list(ids), batches)
    for t in ALL_TABLES:
        if not catalog.table_exists(t.identifier):
            continue
        flt = table_filter({f.name for f in t.schema.fields}, p.usernames, p.video_ids, p.batch_ids,
                           by_batch=t is OPS_QUALITY_CHECKS)
        if flt is not None:
            p.rows[t.identifier] = read_table(catalog.load_table(t.identifier), flt).num_rows
    return p


def execute(p: PurgePlan, catalog: Any, clickhouse: Any) -> None:
    for t in ALL_TABLES:
        if not p.rows.get(t.identifier):
            continue
        flt = table_filter({f.name for f in t.schema.fields}, p.usernames, p.video_ids, p.batch_ids,
                           by_batch=t is OPS_QUALITY_CHECKS)
        catalog.load_table(t.identifier).delete(delete_filter=flt)
        print(f"{t.identifier}: xoá {p.rows[t.identifier]}")

    db = ClickHouseConfig().database
    for ch in CH_TABLES:
        cond = "username IN {u:Array(String)}" + (" OR video_id IN {ids:Array(String)}"
                                                  if ch == "video_predictions" else "")
        clickhouse.command(f"ALTER TABLE {db}.{ch} DELETE WHERE {cond} SETTINGS mutations_sync = 2",
                           parameters={"u": p.usernames, "ids": p.video_ids})
        print(f"{db}.{ch}: đã xoá")

    cfg = MinioConfig()
    lake = s3_filesystem(cfg)
    derived = [f"{cfg.bucket}/{paths.frame(v, k)}" for v in p.video_ids for k in range(paths.N_FRAMES)]
    derived += [f"{cfg.bucket}/{paths.audio(v)}" for v in p.video_ids]
    existing = [x for x in derived if lake.exists(x)]
    if existing:
        lake.rm(existing)
    crawler = crawler_minio_config()
    raw_fs = s3_filesystem(crawler)
    n_raw = 0
    for v in p.video_ids:
        prefix = f"{crawler.raw_bucket}/{paths.raw_prefix(v)}"
        if raw_fs.exists(prefix):
            raw_fs.rm(prefix, recursive=True)
            n_raw += 1
    print(f"MinIO: xoá {len(existing)} file derived/, {n_raw} thư mục raw/videos/")


def purge(usernames: Sequence[str], *, video_ids: Sequence[str] = (), batch_ids: Sequence[str] = (),
          yes: bool = False, catalog: Any = None, clickhouse: Any = None) -> PurgePlan:
    if catalog is None:
        from vicap.iceberg.catalog import load_lakehouse_catalog

        catalog = load_lakehouse_catalog()
    p = plan(catalog, usernames, video_ids=video_ids, batch_ids=batch_ids)
    print(p.summary())
    if yes:
        if clickhouse is None:
            from vicap.clickhouse.client import get_clickhouse_client

            clickhouse = get_clickhouse_client()
        execute(p, catalog, clickhouse)
    else:
        print("chưa xoá gì (thêm --yes để xoá)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--creator", action="append", default=[], help="username (lặp được)")
    ap.add_argument("--video-id", action="append", default=[], help="video_id thêm (lặp được)")
    ap.add_argument("--batch-id", action="append", default=[], help="lô xoá ops.quality_checks (lặp được)")
    ap.add_argument("--yes", action="store_true", help="xoá thật")
    args = ap.parse_args(argv)
    if not args.creator and not args.video_id:
        ap.error("cần --creator hoặc --video-id")

    setup_logging()
    purge([c.lstrip("@") for c in args.creator], video_ids=args.video_id, batch_ids=args.batch_id, yes=args.yes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
