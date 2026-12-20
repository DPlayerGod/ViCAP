"""Dataset cho huấn luyện (cell 6, 8, 24 của notebook).

``load_dataset`` đọc ``dataset.csv`` + ``label_list.json`` (bỏ ``Need_Fix``), dựng ma trận nhãn ``Y``, creator của
từng video, đường dẫn 8 frame và loại media (``video`` / ``slideshow``). Thứ tự dòng = thứ tự ``dataset.csv``; mọi
chỉ số (fold, OOF, cache embedding) đều theo thứ tự này.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from loguru import logger

CREATOR_CANDS = ["username", "author_username", "author_unique_id", "unique_id", "author", "creator", "channel"]
_ID_RE = re.compile(r"(\d{15,})")


@dataclass
class Dataset:
    df: pd.DataFrame
    label_list: list[str]
    Y: np.ndarray  # (n, L) float32
    creator: np.ndarray  # (n,) username chữ thường, bỏ @; thiếu = "unknown"
    creator_col: str
    frame_paths: list[list[str | None]]  # n_frames đường dẫn / video (None = thiếu)
    has_frames: bool
    media_type: dict[str, str] = field(default_factory=dict)

    @property
    def L(self) -> int:
        return len(self.label_list)

    @property
    def label_cols(self) -> list[str]:
        return [f"label__{lab}" for lab in self.label_list]

    @property
    def vids(self) -> list[str]:
        return self.df["video_id"].tolist()

    @property
    def ids(self) -> np.ndarray:
        return self.df["video_id"].values

    @property
    def pos_of(self) -> dict[str, int]:
        return {v: i for i, v in enumerate(self.vids)}

    @property
    def has_label(self) -> np.ndarray:
        return self.Y.sum(1) > 0

    @property
    def EL(self) -> np.ndarray:
        """Chỉ số các video có nhãn (mọi video có nhãn đều được đánh giá)."""
        return np.where(self.has_label)[0]

    @property
    def others_j(self) -> int | None:
        return self.label_list.index("Others") if "Others" in self.label_list else None


def group_frames(d: str | None) -> dict[str, list[str]]:
    """Gom ảnh frame theo video_id (trong tên file hoặc tên thư mục cha), sắp theo số cuối tên file.
    Hỗ trợ ``{id}_{k}.jpg``, ``{id}/frame_003.jpg``, ..."""
    groups: dict[str, list[tuple[int, str, str]]] = {}
    if not (d and os.path.isdir(d)):
        return {}
    for dp, _, fns in os.walk(d):
        for f in fns:
            if not f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue
            m = _ID_RE.search(f) or _ID_RE.search(os.path.relpath(dp, d))
            if not m:
                continue
            nums = re.findall(r"\d+", os.path.splitext(f)[0].replace(m.group(1), ""))
            groups.setdefault(m.group(1), []).append((int(nums[-1]) if nums else -1, f, os.path.join(dp, f)))
    return {v: [p for _, _, p in sorted(lst)] for v, lst in groups.items()}


def extract_creator(df: pd.DataFrame) -> tuple[np.ndarray, str]:
    col = next((c for c in CREATOR_CANDS if c in df.columns), None)
    if col:
        s = df[col].fillna("").astype(str)
    else:  # dò cột chứa link tiktok.com/@user/...
        url = next((c for c in df.columns
                    if df[c].astype(str).str.contains(r"tiktok\.com/@", regex=True).mean() > 0.5), None)
        if url is None:
            raise ValueError(f"dataset.csv cần cột creator ({CREATOR_CANDS}) hoặc cột link TikTok")
        col = url + " (@user)"
        s = df[url].astype(str).str.extract(r"tiktok\.com/@([^/?]+)")[0].fillna("")
    return s.str.strip().str.lower().str.lstrip("@").replace("", "unknown").values, col


def load_dataset(dataset_dir: str, frames_dir: str = "", n_frames: int = 8) -> Dataset:
    from model.paths import index_dir

    idx = index_dir(dataset_dir)
    df = pd.read_csv(idx["dataset.csv"], dtype={"video_id": str})
    with open(idx["label_list.json"], encoding="utf-8") as f:
        label_list = [lab for lab in json.load(f) if lab != "Need_Fix"]
    label_cols = [f"label__{lab}" for lab in label_list]
    missing = [c for c in label_cols if c not in df.columns]
    if missing:
        raise ValueError(f"dataset.csv thiếu cột: {missing}")

    df["caption"] = df["caption"].fillna("").astype(str)
    df["hashtag"] = df["hashtag"].fillna("").astype(str).apply(lambda s: s.split(";") if s else [])
    df["caption_hashtag"] = (df["caption"] + " " + df["hashtag"].apply(" ".join)).str.strip()
    if "thumbnail_path" not in df.columns:
        df["thumbnail_path"] = df["video_id"] + ".jpg"
    df["thumbnail_path"] = df["thumbnail_path"].fillna("").astype(str).apply(
        lambda p: idx.get(os.path.basename(p)))
    Y = df[label_cols].fillna(0).values.astype(np.float32)
    vids = df["video_id"].tolist()
    if len(set(vids)) != len(vids):
        raise ValueError("video_id bị trùng trong dataset.csv")

    creator, creator_col = extract_creator(df)
    has_label = Y.sum(1) > 0
    logger.info("Số video: {} | số nhãn: {} | không có nhãn: {} | creator: {}",
                len(df), len(label_list), int((~has_label).sum()), len(set(creator)))

    frames = group_frames(frames_dir)
    frame_paths: list[list[str | None]] = []
    for v in vids:
        ps = frames.get(v, [])
        if ps and len(ps) != n_frames:
            ps = [ps[int(round(x))] for x in np.linspace(0, len(ps) - 1, n_frames)]
        frame_paths.append(list(ps) if ps else [None] * n_frames)
    n_with = sum(any(ps) for ps in frame_paths)
    has_frames = n_with >= 0.5 * len(vids)
    logger.info("Video có frame: {}/{} -> has_frames={}", n_with, len(vids), has_frames)

    media_type: dict[str, str] = {}
    fidx = index_dir(frames_dir)
    manifest = fidx.get("frames_manifest.csv")
    if manifest:
        mf = pd.read_csv(manifest, dtype={"video_id": str})
        media_type = dict(zip(mf["video_id"], mf["media_type"], strict=True))
    df["media_type"] = df["video_id"].map(media_type).fillna("unknown")
    return Dataset(df=df, label_list=label_list, Y=Y, creator=creator, creator_col=creator_col,
                   frame_paths=frame_paths, has_frames=has_frames, media_type=media_type)
