"""Cache embedding ``.npz`` (cell 8 của notebook).

Mỗi file lưu ``ids`` (video_id) và ``X``. Tên file: ``{name}[_{md5(content)[:8]}]__{cache_tag}.npz``: nội dung text
đầu vào đổi (vd. thêm transcript) thì hash đổi, cache cũ tự bị bỏ qua. Khi đọc, file phải có đủ mọi video hiện tại;
cache tìm ở input + ``cache_dirs`` + ``work_dir`` (ưu tiên cao nhất). Giữ đúng cách đặt tên của notebook để dùng lại
được output Kaggle.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable, Iterable

import numpy as np
from loguru import logger

from model.paths import Finder


class FeatureUnavailable(RuntimeError):
    """Không có cache và không được (hoặc không thể) tính lại đặc trưng."""


def content_hash(content: Iterable) -> str:
    return hashlib.md5("\x1f".join(map(str, content)).encode("utf-8")).hexdigest()[:8]


def cache_name(name: str, cache_tag: str, content: Iterable | None = None) -> str:
    if content is not None:
        name += "_" + content_hash(content)
    return f"{name}__{cache_tag}"


class EmbCache:
    def __init__(self, finder: Finder, work_dir: str, vids: list[str], cache_tag: str, compute: bool = True):
        self.finder, self.work_dir, self.vids = finder, work_dir, vids
        self.cache_tag, self.compute = cache_tag, compute

    def load(self, full_name: str, dtype=np.float32) -> np.ndarray | None:
        for p in reversed(self.finder.find(full_name + ".npz")):
            z = np.load(p, allow_pickle=False)
            pos = {v: i for i, v in enumerate(z["ids"].tolist())}
            if all(v in pos for v in self.vids):
                logger.info("[cache] {} <- {}", full_name, p)
                return z["X"][[pos[v] for v in self.vids]].astype(dtype)
        return None

    def get(self, name: str, fn: Callable[[], np.ndarray], content: Iterable | None = None,
            dtype=np.float32) -> np.ndarray:
        """Đọc cache nếu đủ video, không thì gọi ``fn()`` rồi lưu vào ``work_dir``."""
        full = cache_name(name, self.cache_tag, content)
        X = self.load(full, dtype)
        if X is not None:
            return X
        if not self.compute:
            raise FeatureUnavailable(f"không có cache {full}.npz đủ {len(self.vids)} video (compute_features=False)")
        X = np.asarray(fn(), dtype=dtype)
        os.makedirs(self.work_dir, exist_ok=True)
        np.savez(os.path.join(self.work_dir, full + ".npz"), ids=np.array(self.vids), X=X)
        logger.info("[saved] {} {}", full, X.shape)
        return X
