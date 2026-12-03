"""``silver_clean`` (Spark), phần creator: ``bronze.videos_raw.raw_json`` → ``silver.creators``, khoá ``username``.

``raw_json`` là ``itemStruct`` gốc, trong đó có ``author`` (nickname, signature = bio, verified…) và ``authorStats``
(follower, following, tổng tim, tổng video). Mỗi creator giữ bản crawl mới nhất (``crawl_ts`` lớn nhất, hoà thì
``batch_id`` lớn hơn). Ghi bằng ``MERGE INTO`` như ``silver.videos``: chỉ cập nhật khi bản này crawl sau bản đang có.

Import pyspark bên trong hàm: module này chỉ chạy trong image Airflow (có Java + jar Iceberg).
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from vicap.iceberg.tables import SILVER_CREATORS_SCHEMA
from vicap.silver.videos import MergeCounts

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

CREATOR_COLUMNS: tuple[str, ...] = tuple(f.name for f in SILVER_CREATORS_SCHEMA.fields)


def build_creators(bronze: DataFrame, updated_at: datetime) -> DataFrame:
    """Dòng Bronze → một dòng ``silver.creators`` / creator (đúng thứ tự cột của schema)."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    def js(path: str):
        return F.get_json_object(F.col("raw_json"), path)

    def stat(name: str):
        # authorStatsV2 trả số dạng chuỗi, authorStats dạng số; lấy cái nào có
        return F.coalesce(js(f"$.authorStatsV2.{name}"), js(f"$.authorStats.{name}")).cast("long")

    rows = bronze.filter(F.col("raw_json").isNotNull() & F.col("username").isNotNull())
    w = Window.partitionBy(F.lower("username")).orderBy(F.col("crawl_ts").desc(), F.col("batch_id").desc())
    latest = rows.withColumn("_rn", F.row_number().over(w)).filter(F.col("_rn") == 1)
    cols = {
        "username": F.lower("username"),
        "unique_id": F.coalesce(js("$.author.uniqueId"), F.col("username")),
        "nickname": js("$.author.nickname"),
        "bio": js("$.author.signature"),
        "verified": js("$.author.verified").cast("boolean"),
        "private_account": js("$.author.privateAccount").cast("boolean"),
        "follower_count": stat("followerCount"),
        "following_count": stat("followingCount"),
        "heart_count": F.coalesce(stat("heartCount"), stat("heart")),
        "video_count": stat("videoCount"),
        "crawl_ts": F.col("crawl_ts"),
        "batch_id": F.col("batch_id"),
        "updated_at": F.lit(updated_at).cast("timestamp"),
    }
    return latest.select(*(cols[c].alias(c) for c in CREATOR_COLUMNS))


def merge_creators(spark: SparkSession, src: DataFrame, target: str) -> MergeCounts:
    """``MERGE INTO target`` theo ``username``. Không có gì đổi thì không commit snapshot rỗng."""
    from pyspark.sql import functions as F

    current = spark.table(target).select("username", F.col("crawl_ts").alias("_t_crawl_ts"))
    joined = src.join(current, "username", "left")
    is_new = F.col("_t_crawl_ts").isNull()
    changes = joined.filter(is_new | (F.col("crawl_ts") > F.col("_t_crawl_ts")))
    total = src.count()
    inserted = changes.filter(is_new).count()
    updated = changes.count() - inserted
    counts = MergeCounts(inserted=inserted, updated=updated, unchanged=total - inserted - updated)
    if inserted + updated == 0:
        return counts

    changes.select(*CREATOR_COLUMNS).createOrReplaceTempView("_silver_creator_changes")
    spark.sql(f"""
        MERGE INTO {target} t
        USING _silver_creator_changes s
        ON t.username = s.username
        WHEN MATCHED AND s.crawl_ts > t.crawl_ts THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
    """)
    return counts
