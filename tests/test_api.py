"""API web app (vicap.api.app) với ClickHouse + S3 giả, không cần Docker. Chuyển từ test_profiles.py của ct-platform."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from vicap.api.app import app, get_db, get_s3  # noqa: E402
from vicap.config import P1_LABELS  # noqa: E402

T = datetime(2026, 11, 26, 8, 15)


def _probs(**kw: float) -> list[float]:
    return [kw.get(lb, 0.01) for lb in P1_LABELS]


VIDEOS = [
    {"video_id": "7001", "username": "Hung.RV", "probs": _probs(Tech=0.93), "labels": ["Tech"], "predicted_at": T,
     "caption": "review laptop", "posted_at": datetime(2026, 11, 1, 12, tzinfo=UTC), "play_count": 1000,
     "like_count": 0, "comment_count": None, "share_count": 5, "save_count": 5,
     "thumbnail_key": "videos/7001/cover.jpg"},
    {"video_id": "7002", "username": "Hung.RV", "probs": _probs(Tech=0.8, Others=0.1), "labels": ["Tech"],
     "predicted_at": T, "caption": None, "posted_at": None, "play_count": None, "like_count": None,
     "comment_count": None, "share_count": None, "save_count": None, "thumbnail_key": None},
    {"video_id": "8001", "username": "cot.pho.tho", "probs": _probs(Food_Cooking=0.9), "labels": ["Food_Cooking"],
     "predicted_at": T, "caption": "phở", "posted_at": None, "play_count": 5, "like_count": 3, "comment_count": 1,
     "share_count": 0, "save_count": 0, "thumbnail_key": "videos/8001/cover.png"},
]
PROFILES = [{"username": "Hung.RV", "n_videos": 2, "label_ratios": [0.05] * 19, "main_label": "Tech",
             "confidence": "high", "updated_at": T}]
METAS = [{"username": "hung.rv", "unique_id": "Hung.RV", "nickname": "Hưng RV", "bio": "Review công nghệ",
          "verified": True, "private_account": False, "follower_count": 23100, "following_count": 12,
          "heart_count": 604600, "video_count": 153, "crawl_ts": T}]


def _ratios(**kw: float) -> list[float]:
    labels = [lb for lb in P1_LABELS if lb != "Others"]
    return [kw.get(lb, 0.0) for lb in labels]


# chụp lần 2 giữ nguyên hồ sơ, lần 3 nghiêng hẳn sang Food_Review
HISTORY = [
    {"username": "hung.rv", "snapshot_date": date(2026, 11, 30), "n_videos": 10, "label_ratios": _ratios(Tech=1.0),
     "main_label": "Tech", "confidence": "high", "updated_at": T},
    {"username": "hung.rv", "snapshot_date": date(2026, 11, 26), "n_videos": 10, "label_ratios": _ratios(Tech=1.0),
     "main_label": "Tech", "confidence": "high", "updated_at": T},
    {"username": "hung.rv", "snapshot_date": date(2026, 12, 3), "n_videos": 20,
     "label_ratios": _ratios(Tech=0.5, Food_Review=0.5), "main_label": None, "confidence": "low", "updated_at": T},
]


MP4 = bytes(range(256)) * 4  # 1024 byte giả làm video


class _Res:
    def __init__(self, rows: list[dict], cols: list[str]):
        self.column_names = cols
        self.result_rows = [tuple(r[c] for c in cols) for r in rows]


class FakeDB:
    def __init__(self, fail: bool = False):
        self.fail = fail

    def query(self, sql: str, parameters: dict | None = None):
        if self.fail:
            raise ConnectionError("down")
        params = parameters or {}
        wanted = {params["u"]} if "u" in params else set(params["us"]) if "us" in params else None

        def keep(username: str) -> bool:
            return wanted is None or username.lower() in wanted

        if "creator_profile_history" in sql:
            rows = sorted((h for h in HISTORY if keep(h["username"])), key=lambda h: h["snapshot_date"])
            return _Res(rows, [c for c in HISTORY[0] if c != "username"])
        if "creator_meta" in sql:
            return _Res([m for m in METAS if keep(m["username"])], list(METAS[0]))
        if "creator_profiles" in sql:
            return _Res([p for p in PROFILES if keep(p["username"])], list(PROFILES[0]))
        if "video_predictions" in sql:
            return _Res([v for v in VIDEOS if keep(v["username"])], list(VIDEOS[0]))
        rows = [{"thumbnail_key": v["thumbnail_key"]} for v in VIDEOS if v["video_id"] == parameters["v"]]
        return _Res(rows, ["thumbnail_key"])


class FakeS3:
    def __init__(self):
        self.read: list[str] = []

    def size(self, path: str) -> int:
        if path != "raw/videos/7001/video.mp4":
            raise FileNotFoundError(path)
        return len(MP4)

    def cat_file(self, path: str, start: int | None = None, end: int | None = None) -> bytes:
        self.read.append(path)
        if path.endswith("video.mp4"):
            return MP4[start:end]
        if path.endswith("8001/cover.png"):
            raise FileNotFoundError(path)
        return b"\xff\xd8jpeg"

    def glob(self, pattern: str) -> list[str]:
        return ["raw/creators/hung.rv/avatar.webp"] if pattern == "raw/creators/hung.rv/avatar.*" else []


@pytest.fixture
def s3() -> FakeS3:
    return FakeS3()


@pytest.fixture
def client(s3: FakeS3):
    app.dependency_overrides[get_db] = FakeDB
    app.dependency_overrides[get_s3] = lambda: s3
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_creator_list_groups_by_username(client) -> None:
    body = client.get("/api/creators").json()
    assert [c["username"] for c in body] == ["cot.pho.tho", "Hung.RV"]
    assert body[0]["profile"] is None
    assert body[0]["stats"] is None and body[0]["followers"] is None and body[0]["bio"] == {"VI": "", "EN": ""}
    assert body[1]["profile"]["mainLabel"] == "Tech"
    assert len(body[1]["profile"]["labelRatios"]) == 19 and "Others" not in body[1]["profile"]["labelRatios"]


def test_creator_profile_contract(client) -> None:
    body = client.get("/api/creators/@hung.rv").json()  # bỏ @, không phân biệt hoa thường
    assert set(body) == {"id", "username", "nickname", "avatar", "bio", "followers", "stats", "engagement", "demo",
                         "videos", "profile"}
    assert body["nickname"] == "Hưng RV" and body["bio"] == {"VI": "Review công nghệ", "EN": "Review công nghệ"}
    assert body["followers"] == 23100 and body["avatar"] == "/api/avatars/hung.rv"
    assert body["stats"] == {"following": 12, "hearts": 604600, "videos": 153, "verified": True,
                             "crawledAt": "2026-11-26T08:15:00+00:00"}
    # chỉ video 7001 có lượt xem: (0 + 0 + 5 + 5) / 1000
    assert body["engagement"] == {"videos": 1, "avgViews": 1000, "avgLikes": 0, "avgComments": 0, "rate": 0.01}
    first, second = body["videos"]
    assert first == {
        "id": "7001", "title": "review laptop", "thumbnail": "/api/thumbnails/7001", "video": "/api/videos/7001",
        "publishedAt": "2026-11-01T12:00:00+00:00", "likes": 0, "comments": None, "shares": 5, "saves": 5,
        "views": 1000,
        "caption": "review laptop", "url": "https://www.tiktok.com/@Hung.RV/video/7001",
        "labelSource": "inference", "predictions": [{"label": "Tech", "confidence": 0.93}],
    }
    # thiếu metadata: giữ None (FE hiện "—"), không giả lập 0
    assert second["thumbnail"] is None and second["publishedAt"] is None and second["likes"] is None
    assert second["title"] == ""


def test_unknown_or_empty_creator(client) -> None:
    assert client.get("/api/creators/nobody").status_code == 404
    assert client.get("/api/creators/@").status_code == 422


def test_clickhouse_down_is_503(client) -> None:
    app.dependency_overrides[get_db] = lambda: FakeDB(fail=True)
    assert client.get("/api/creators").status_code == 503
    assert client.get("/api/creators/hung.rv").status_code == 503


def test_thumbnail_from_raw_bucket(client, s3: FakeS3) -> None:
    r = client.get("/api/thumbnails/7001")
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert r.content == b"\xff\xd8jpeg" and "max-age" in r.headers["cache-control"]
    assert s3.read == ["raw/videos/7001/cover.jpg"]
    assert client.get("/api/thumbnails/7002").status_code == 404  # không có key
    assert client.get("/api/thumbnails/8001").status_code == 404  # key có nhưng object mất
    assert client.get("/api/thumbnails/9999").status_code == 404


def test_avatar_from_raw_bucket(client, s3: FakeS3) -> None:
    r = client.get("/api/avatars/Hung.RV")
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
    assert s3.read == ["raw/creators/hung.rv/avatar.webp"]
    assert client.get("/api/avatars/cot.pho.tho").status_code == 404
    assert client.get("/api/avatars/a%2Fb").status_code == 404  # username lạ: không đọc ngoài creators/


def test_history_ordered_with_drift(client) -> None:
    body = client.get("/api/creators/@HUNG.RV/history").json()
    assert body["username"] == "hung.rv" and len(body["labels"]) == 19 and "Others" not in body["labels"]
    snaps = body["snapshots"]
    assert [s["date"] for s in snaps] == ["2026-11-26", "2026-11-30", "2026-12-03"]
    assert [s["similarityToPrevious"] for s in snaps] == [None, 1.0, 0.7071]  # cos(Tech, Tech+Food_Review)
    assert snaps[2]["mainLabel"] is None and snaps[2]["nVideos"] == 20
    assert snaps[2]["labelRatios"]["Food_Review"] == 0.5
    assert client.get("/api/creators/cot.pho.tho/history").status_code == 404


def test_compare_two_creators(client) -> None:
    body = client.get("/api/compare", params=[("u", "cot.pho.tho"), ("u", "@Hung.RV")]).json()
    assert [c["username"] for c in body["creators"]] == ["cot.pho.tho", "Hung.RV"]  # đúng thứ tự truyền vào
    assert all("videos" not in c for c in body["creators"])
    assert [c["nAnalysed"] for c in body["creators"]] == [1, 2]
    assert body["creators"][1]["nickname"] == "Hưng RV" and body["creators"][1]["engagement"]["rate"] == 0.01
    # cot.pho.tho chưa có hồ sơ pipeline → không tính được cosine
    assert body["similarity"] == [[None, None], [None, 1.0]]


def test_compare_validation(client) -> None:
    assert client.get("/api/compare", params=[("u", "hung.rv")]).status_code == 422
    assert client.get("/api/compare", params=[("u", "hung.rv"), ("u", "@HUNG.RV")]).status_code == 422  # trùng
    four = [("u", x) for x in ("a", "b", "c", "d")]
    assert client.get("/api/compare", params=four).status_code == 422
    r = client.get("/api/compare", params=[("u", "hung.rv"), ("u", "nobody")])
    assert r.status_code == 404 and "nobody" in r.json()["detail"]
    assert client.get("/api/compare").status_code == 422


def test_video_stream_supports_range(client) -> None:
    full = client.get("/api/videos/7001")
    assert full.status_code == 200 and full.headers["content-type"] == "video/mp4" and full.content == MP4
    assert full.headers["accept-ranges"] == "bytes"
    part = client.get("/api/videos/7001", headers={"Range": "bytes=100-199"})
    assert part.status_code == 206 and part.content == MP4[100:200]
    assert part.headers["content-range"] == "bytes 100-199/1024"
    tail = client.get("/api/videos/7001", headers={"Range": "bytes=-24"})
    assert tail.status_code == 206 and tail.content == MP4[-24:]
    assert client.get("/api/videos/7001", headers={"Range": "bytes=5000-"}).status_code == 416
    assert client.get("/api/videos/7002").status_code == 404  # slideshow / chưa tải mp4
    assert client.get("/api/videos/abc").status_code == 404  # id không hợp lệ


def test_video_range_is_capped(client, monkeypatch) -> None:
    monkeypatch.setattr("vicap.api.app.VIDEO_CHUNK", 64)
    r = client.get("/api/videos/7001", headers={"Range": "bytes=0-"})
    assert r.status_code == 206 and r.headers["content-range"] == "bytes 0-63/1024" and len(r.content) == 64
