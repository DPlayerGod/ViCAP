"""API cho web app (``apps/frontend``, gốc từ ct-platform của Thanh): hồ sơ creator đọc từ ClickHouse ``vicap.*``.

- ``GET /api/creators``: mọi creator có dự đoán.
- ``GET /api/creators/{username}``: một creator (bỏ ``@``, không phân biệt hoa thường).
- ``GET /api/thumbnails/{video_id}``: ảnh bìa, đọc từ bucket ``raw`` bằng key ``vicap-pipeline`` (chỉ đọc).
- ``GET /api/videos/{video_id}``: file ``video.mp4`` gốc trong bucket ``raw`` (hỗ trợ ``Range`` để trình duyệt
  phát / tua); FE dùng để xem trước khi rê chuột, khỏi phụ thuộc trình phát TikTok. Bài slideshow không có mp4 → 404.
- ``GET /api/avatars/{username}``: avatar crawler đã lưu ở ``raw/creators/{username}/avatar.{ext}``.
- ``GET /api/creators/{username}/history``: ảnh chụp hồ sơ nhãn theo ngày (``creator_profile_history``), kèm cosine
  với ảnh chụp liền trước để thấy creator đổi hướng nội dung.
- ``GET /api/compare?u=a&u=b[&u=c]``: so 2–3 creator (thông tin tóm tắt, không kèm video) + ma trận cosine giữa
  các hồ sơ nhãn ``label_ratios``.

JSON giữ đúng hợp đồng FE đang dùng (``src/types/dataset.ts``), thêm:

- ``nickname``, ``bio``, ``followers``, ``avatar``, ``stats`` (following, tổng tim, tổng video, verified):
  ``vicap.creator_meta`` (hồ sơ TikTok ở lần crawl mới nhất);
- ``engagement``: tính trên các video đã crawl (lượt xem / thích / bình luận trung bình, tỉ lệ tương tác);
- ``profile``: ``vicap.creator_profiles`` (hồ sơ nhãn do pipeline tính).

Dữ liệu do ``load_clickhouse`` nạp; bảng dùng ``FINAL``. Chạy trên host (cần ClickHouse, MinIO;
``uv sync --extra api``)::

    uv run uvicorn vicap.api.app:app --port 8000 --reload
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from datetime import UTC, datetime
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Response
from loguru import logger

from vicap.config import P1_LABELS, MinioConfig, ModelConfig
from vicap.storage.paths import VIDEO_FILE, raw_avatar_prefix, raw_video

PROFILE_LABELS = ModelConfig().profile_labels
IMAGE_TYPES = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png", "webp": "image/webp"}
CACHE = {"Cache-Control": "public, max-age=86400"}
VIDEO_CHUNK = 2 * 1024 * 1024  # mỗi phản hồi 206 tối đa 2 MiB; trình duyệt tự xin đoạn tiếp
_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")

VIDEOS_SQL = """
SELECT p.video_id, p.username, p.probs, p.labels, p.predicted_at,
       m.caption, m.posted_at, m.play_count, m.like_count, m.comment_count, m.share_count, m.save_count,
       m.thumbnail_key
FROM vicap.video_predictions AS p FINAL
LEFT JOIN (SELECT * FROM vicap.video_meta FINAL) AS m ON m.video_id = p.video_id
{where}
ORDER BY p.username, m.posted_at DESC, p.video_id
"""
PROFILES_SQL = """
SELECT username, n_videos, label_ratios, main_label, confidence, updated_at
FROM vicap.creator_profiles FINAL {where}
"""
CREATORS_SQL = """
SELECT username, unique_id, nickname, bio, verified, private_account, follower_count, following_count, heart_count,
       video_count, crawl_ts
FROM vicap.creator_meta FINAL {where}
"""
HISTORY_SQL = """
SELECT snapshot_date, n_videos, label_ratios, main_label, confidence, updated_at
FROM vicap.creator_profile_history FINAL
WHERE lower(username) = {u:String}
ORDER BY snapshot_date
"""
THUMBNAIL_SQL = "SELECT thumbnail_key FROM vicap.video_meta FINAL WHERE video_id = {v:String} LIMIT 1"

app = FastAPI(title="ViCAP creator API")

@lru_cache(maxsize=1)
def _clickhouse():
    from vicap.clickhouse.client import get_clickhouse_client

    # FastAPI chạy endpoint đồng bộ trên threadpool, nhiều request dùng chung client. Client có session thì ClickHouse
    # từ chối truy vấn song song trong cùng session → tắt session (pool HTTP của clickhouse-connect an toàn đa luồng).
    return get_clickhouse_client(autogenerate_session_id=False)


def get_db() -> Any:
    return _clickhouse()


DB = Annotated[Any, Depends(get_db)]


@lru_cache(maxsize=1)
def _s3():
    from vicap.storage.objects import s3_filesystem

    return s3_filesystem()


def get_s3() -> Any:
    return _s3()


S3 = Annotated[Any, Depends(get_s3)]


def _rows(db: Any, sql: str, parameters: dict | None = None) -> list[dict]:
    try:
        res = db.query(sql, parameters=parameters or {})
    except Exception as e:  # mất kết nối, bảng chưa tạo…
        logger.warning("ClickHouse: {}", e)
        raise HTTPException(status_code=503, detail="ClickHouse unavailable") from None
    return [dict(zip(res.column_names, r, strict=True)) for r in res.result_rows]


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=UTC)).astimezone(UTC).isoformat()


def _count(value: Any) -> int | None:
    return int(value) if value is not None and value >= 0 else None


def video_json(row: dict) -> dict:
    probs = dict(zip(P1_LABELS, row["probs"], strict=False)) if len(row["probs"]) == len(P1_LABELS) else {}
    caption = row.get("caption") or ""
    return {
        "id": row["video_id"],
        "title": caption,
        "thumbnail": f"/api/thumbnails/{row['video_id']}" if row.get("thumbnail_key") else None,
        "video": f"/api/videos/{row['video_id']}",
        "publishedAt": _iso(row.get("posted_at")),
        "likes": _count(row.get("like_count")),
        "comments": _count(row.get("comment_count")),
        "shares": _count(row.get("share_count")),
        "saves": _count(row.get("save_count")),
        "views": _count(row.get("play_count")),
        "caption": caption,
        "url": f"https://www.tiktok.com/@{row['username']}/video/{row['video_id']}",
        "labelSource": "inference",
        "predictions": [
            {"label": lb, "confidence": round(float(probs[lb]), 4) if lb in probs else None} for lb in row["labels"]
        ],
    }


def profile_json(row: dict | None) -> dict | None:
    if row is None:
        return None
    return {
        "nVideos": row["n_videos"],
        "labelRatios": dict(zip(PROFILE_LABELS, (round(float(x), 4) for x in row["label_ratios"]), strict=False)),
        "mainLabel": row["main_label"],
        "confidence": row["confidence"],
        "updatedAt": _iso(row["updated_at"]),
    }


def engagement_json(videos: list[dict]) -> dict | None:
    """Trên video đã crawl có lượt xem: trung bình xem / thích / bình luận và
    tỉ lệ tương tác = Σ(thích + bình luận + chia sẻ + lưu) / Σ xem."""
    seen = [v for v in videos if (v.get("play_count") or 0) > 0]
    if not seen:
        return None

    def total(col: str) -> int:
        return sum(v.get(col) or 0 for v in seen)

    views = total("play_count")
    interactions = sum(total(c) for c in ("like_count", "comment_count", "share_count", "save_count"))
    n = len(seen)
    return {
        "videos": n,
        "avgViews": round(views / n),
        "avgLikes": round(total("like_count") / n),
        "avgComments": round(total("comment_count") / n),
        "rate": round(interactions / views, 4),
    }


def cosine(a: list[float] | None, b: list[float] | None) -> float | None:
    """Cosine giữa hai vector ``label_ratios``; thiếu một bên hoặc vector 0 → ``None``."""
    if not a or not b or len(a) != len(b):
        return None
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    if not na or not nb:
        return None
    return round(sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb), 4)


def creator_json(videos: list[dict], profile: dict | None, meta: dict | None, *, with_videos: bool = True) -> dict:
    username = videos[0]["username"]
    meta = meta or {}
    bio = meta.get("bio") or ""
    out = {
        "id": username,
        "username": username,
        "nickname": meta.get("nickname") or None,
        "avatar": f"/api/avatars/{username.lower()}",
        "bio": {"VI": bio, "EN": bio},
        "followers": _count(meta.get("follower_count")),
        "stats": {
            "following": _count(meta.get("following_count")),
            "hearts": _count(meta.get("heart_count")),
            "videos": _count(meta.get("video_count")),
            "verified": bool(meta.get("verified")),
            "crawledAt": _iso(meta.get("crawl_ts")),
        } if meta else None,
        "engagement": engagement_json(videos),
        "demo": False,
        "videos": [video_json(v) for v in videos],
        "profile": profile_json(profile),
    }
    if not with_videos:
        del out["videos"]
        out["nAnalysed"] = len(videos)
    return out


def _username(raw: str) -> str:
    username = raw.strip().removeprefix("@").lower()
    if not username:
        raise HTTPException(status_code=422, detail="Username required")
    return username


@app.get("/api/creators")
def all_creators(db: DB) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in _rows(db, VIDEOS_SQL.format(where="")):
        grouped[row["username"].lower()].append(row)
    profiles = {r["username"].lower(): r for r in _rows(db, PROFILES_SQL.format(where=""))}
    metas = {r["username"]: r for r in _rows(db, CREATORS_SQL.format(where=""))}
    return [creator_json(rows, profiles.get(u), metas.get(u)) for u, rows in sorted(grouped.items())]


@app.get("/api/creators/{username}")
def creator_profile(username: str, db: DB) -> dict:
    params = {"u": _username(username)}
    videos = _rows(db, VIDEOS_SQL.format(where="WHERE lower(p.username) = {u:String}"), params)
    if not videos:
        raise HTTPException(status_code=404, detail="Creator has no predictions")
    profiles = _rows(db, PROFILES_SQL.format(where="WHERE lower(username) = {u:String}"), params)
    metas = _rows(db, CREATORS_SQL.format(where="WHERE username = {u:String}"), params)
    return creator_json(videos, profiles[0] if profiles else None, metas[0] if metas else None)


@app.get("/api/creators/{username}/history")
def creator_history(username: str, db: DB) -> dict:
    """Ảnh chụp hồ sơ theo ngày, cũ → mới.

    ``similarityToPrevious``: cosine với ảnh chụp liền trước (lần đầu ``None``).
    """
    u = _username(username)
    rows = _rows(db, HISTORY_SQL, {"u": u})
    if not rows:
        raise HTTPException(status_code=404, detail="Creator has no profile history")
    snapshots, prev = [], None
    for r in rows:
        ratios = [float(x) for x in r["label_ratios"]]
        snapshots.append({
            "date": r["snapshot_date"].isoformat(),
            **profile_json(r),
            "similarityToPrevious": cosine(prev, ratios),
        })
        prev = ratios
    return {"username": u, "labels": list(PROFILE_LABELS), "snapshots": snapshots}


@app.get("/api/compare")
def compare(db: DB, u: Annotated[list[str], Query(description="2–3 username, lặp tham số: ?u=a&u=b")]) -> dict:
    """Tóm tắt 2–3 creator theo đúng thứ tự truyền vào + ma trận cosine giữa các hồ sơ nhãn."""
    names = list(dict.fromkeys(_username(x) for x in u))  # bỏ trùng, giữ thứ tự
    if not 2 <= len(names) <= 3:
        raise HTTPException(status_code=422, detail="Compare needs 2-3 distinct usernames")
    params = {"us": names}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in _rows(db, VIDEOS_SQL.format(where="WHERE lower(p.username) IN {us:Array(String)}"), params):
        grouped[row["username"].lower()].append(row)
    missing = [n for n in names if n not in grouped]
    if missing:
        raise HTTPException(status_code=404, detail=f"No predictions for: {', '.join(missing)}")
    profiles = {r["username"].lower(): r for r in
                _rows(db, PROFILES_SQL.format(where="WHERE lower(username) IN {us:Array(String)}"), params)}
    metas = {r["username"]: r for r in
             _rows(db, CREATORS_SQL.format(where="WHERE username IN {us:Array(String)}"), params)}
    vectors = [[float(x) for x in profiles[n]["label_ratios"]] if n in profiles else None for n in names]
    return {
        "labels": list(PROFILE_LABELS),
        "creators": [creator_json(grouped[n], profiles.get(n), metas.get(n), with_videos=False) for n in names],
        "similarity": [[cosine(a, b) for b in vectors] for a in vectors],
    }


def _image(s3: Any, key: str) -> Response:
    try:
        data = s3.cat_file(f"{MinioConfig.raw_bucket}/{key}")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Not found") from None
    except Exception as e:
        logger.warning("MinIO: {}", e)
        raise HTTPException(status_code=503, detail="Object storage unavailable") from None
    media_type = IMAGE_TYPES.get(key.rsplit(".", 1)[-1].lower(), "application/octet-stream")
    return Response(data, media_type=media_type, headers=CACHE)


@app.get("/api/thumbnails/{video_id}")
def thumbnail(video_id: str, db: DB, s3: S3) -> Response:
    rows = _rows(db, THUMBNAIL_SQL, {"v": video_id})
    key = rows[0]["thumbnail_key"] if rows else None
    if not key:
        raise HTTPException(status_code=404, detail="No thumbnail")
    return _image(s3, key)


@app.get("/api/videos/{video_id}")
def video(video_id: str, s3: S3, range_: Annotated[str | None, Header(alias="range")] = None) -> Response:
    try:
        path = f"{MinioConfig.raw_bucket}/{raw_video(video_id, VIDEO_FILE)}"
    except ValueError:
        raise HTTPException(status_code=404, detail="No video") from None
    try:
        size = int(s3.size(path))
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No video") from None
    except Exception as e:
        logger.warning("MinIO: {}", e)
        raise HTTPException(status_code=503, detail="Object storage unavailable") from None
    headers = {**CACHE, "Accept-Ranges": "bytes"}
    m = _RANGE.match(range_.strip()) if range_ else None
    if m is None or not (m[1] or m[2]):
        start, end, status = 0, size - 1, 200
    else:
        if m[1]:
            start, end = int(m[1]), int(m[2]) if m[2] else size - 1
        else:  # "bytes=-N": N byte cuối
            start, end = max(0, size - int(m[2])), size - 1
        if start >= size or end < start:
            raise HTTPException(status_code=416, detail="Range not satisfiable",
                                headers={"Content-Range": f"bytes */{size}"})
        end = min(end, size - 1, start + VIDEO_CHUNK - 1)
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    try:
        data = s3.cat_file(path, start=start, end=end + 1)
    except Exception as e:
        logger.warning("MinIO: {}", e)
        raise HTTPException(status_code=503, detail="Object storage unavailable") from None
    return Response(data, status_code=status, media_type="video/mp4", headers=headers)


@app.get("/api/avatars/{username}")
def avatar(username: str, s3: S3) -> Response:
    try:
        prefix = raw_avatar_prefix(username.strip().removeprefix("@"))
    except ValueError:
        raise HTTPException(status_code=404, detail="No avatar") from None
    try:
        found = sorted(s3.glob(f"{MinioConfig.raw_bucket}/{prefix}avatar.*"))
    except Exception as e:
        logger.warning("MinIO: {}", e)
        raise HTTPException(status_code=503, detail="Object storage unavailable") from None
    if not found:
        raise HTTPException(status_code=404, detail="No avatar")
    return _image(s3, found[0].split("/", 1)[1])


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}
