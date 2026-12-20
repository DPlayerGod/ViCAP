"""Tìm dữ liệu và cache (cell 4 của notebook): không phụ thuộc Kaggle lồng thư mục thế nào.

- ``index_dir``: tên file → đường dẫn thật (file trùng tên lấy cái gặp đầu).
- ``resolve_dataset_dir`` / ``resolve_dir``: đường dẫn trong config sai hoặc để trống thì dò theo file đặc trưng
  (``label_list.json`` + ``dataset.csv``, ``audio_index.csv``, ``frames_manifest.csv``).
- ``Finder.find(name)``: mọi file tên ``name`` trong input + cache + work_dir; work_dir đứng cuối = ưu tiên cao nhất.
  Đây là ``find_inputs`` của notebook, thêm ``cache_dirs`` cho máy local.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

from loguru import logger


def index_dir(d: str | os.PathLike | None) -> dict[str, str]:
    idx: dict[str, str] = {}
    if d and os.path.isdir(d):
        for dp, _, fns in os.walk(d):
            for f in fns:
                idx.setdefault(f, os.path.join(dp, f))
    return idx


def _rows(p: str) -> int:
    try:
        with open(p, encoding="utf-8-sig") as f:
            return sum(1 for _ in f) - 1
    except OSError:
        return -1


def resolve_dataset_dir(path: str, input_root: str) -> str:
    if path and (os.path.exists(os.path.join(path, "label_list.json")) or "dataset.csv" in index_dir(path)):
        return path
    cands = [os.path.dirname(p) for p in glob.glob(os.path.join(input_root, "**", "label_list.json"), recursive=True)
             if os.path.exists(os.path.join(os.path.dirname(p), "dataset.csv"))]
    if not cands:
        raise FileNotFoundError(f"Không tìm thấy dataset (label_list.json + dataset.csv) trong {input_root}")
    best = max(cands, key=lambda d: _rows(os.path.join(d, "dataset.csv")))  # bản nhiều video nhất = bản mới
    logger.info("[auto] dataset_dir -> {}", best)
    return best


def resolve_dir(path: str, label: str, input_root: str, marker: str | None = None,
                name_glob: str | None = None) -> str:
    if path and os.path.isdir(path):
        return path
    hits: list[str] = []
    if marker:
        hits = [os.path.dirname(p) for p in glob.glob(os.path.join(input_root, "**", marker), recursive=True)]
    if not hits and name_glob:
        hits = [p for p in glob.glob(os.path.join(input_root, "**", name_glob), recursive=True) if os.path.isdir(p)]
    if hits:
        logger.info("[auto] {} -> {}", label, hits[0])
        return hits[0]
    logger.warning("không thấy {} ({!r}); bước cần thư mục này sẽ bị bỏ qua", label, path)
    return path


class Finder:
    """Tìm file cache theo tên trong ``roots`` (đệ quy) rồi ``work_dir`` (không đệ quy, ưu tiên cao nhất)."""

    def __init__(self, roots: list[str], work_dir: str):
        self.roots = [r for r in dict.fromkeys(roots) if r and os.path.isdir(r)]
        self.work_dir = work_dir
        self._index: dict[str, list[str]] | None = None

    def _build(self) -> dict[str, list[str]]:
        idx: dict[str, list[str]] = {}
        work = os.path.abspath(self.work_dir)
        for root in self.roots:
            for dp, _, fns in os.walk(root):
                if os.path.abspath(dp) == work:
                    continue
                for f in fns:
                    idx.setdefault(f, []).append(os.path.join(dp, f))
        return {k: sorted(v) for k, v in idx.items()}

    def find(self, name: str) -> list[str]:
        if self._index is None:
            self._index = self._build()
        work = os.path.join(self.work_dir, name)
        return list(self._index.get(name, [])) + ([work] if os.path.exists(work) else [])

    def refresh(self) -> None:
        self._index = None


def ensure_dir(p: str | os.PathLike) -> Path:
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path
