"""Dữ liệu giả để chạy thử toàn bộ pipeline không cần dữ liệu thật, GPU hay tải model (CI, smoke test).

``make_toy_input(root)`` ghi một dataset nhỏ đúng hợp đồng dữ liệu (``dataset.csv``, ``label_list.json``,
``frames_manifest.csv``, ``transcript_v2.csv``, ``ocr_v2.csv``). ``fake_features(ctx)`` thay các encoder bằng embedding
ngẫu nhiên có tín hiệu nhãn + "dấu vân tay" của creator (để CV theo creator khó hơn CV theo video như dữ liệu thật).
Số chiều nhỏ để train nhanh trên CPU. Không có số nào ở đây mang ý nghĩa thực nghiệm.
"""

from __future__ import annotations

import json
import os
import zlib
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from model.context import Ctx

LABELS = ["Food_Review", "Tech", "Sports", "Lifestyle_Vlog", "Entertainment_Comedy", "Others"]
DIMS = {"T_cap": 32, "T_asr": 32, "T_ocr": 32, "VIS": 48, "V_tsf": 48, "T_caponly": 32, "T_hash": 16,
        "V_clip": 40, "T_visobert": 48, "T_me5": 48, "T_bgem3": 48, "T_asrclean": 48, "V_thumb": 48, "T_all": 32}
N_TOK, N_FR = 12, 8


def make_toy_input(root: str, n_creators: int = 30, per_creator: int = 8, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    d = os.path.join(root, "toy-dataset")
    os.makedirs(d, exist_ok=True)
    rows = []
    vid = 7_000_000_000_000_000_000
    for c in range(n_creators):
        main = rng.choice(len(LABELS) - 1)  # mỗi creator có một chủ đề chính
        for _ in range(per_creator):
            vid += 1
            y = np.zeros(len(LABELS), int)
            r = rng.random()
            if r < 0.08:
                y[-1] = 1  # Others đứng riêng
            else:
                y[main if r < 0.8 else rng.choice(len(LABELS) - 1)] = 1
                if rng.random() < 0.15:
                    y[rng.choice(len(LABELS) - 1)] = 1
            rows.append({"video_id": str(vid), "username": f"creator_{c:02d}",
                         "caption": f"video {vid % 1000} của kênh {c}", "hashtag": "toy;demo",
                         **{f"label__{lab}": int(v) for lab, v in zip(LABELS, y, strict=True)}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(d, "dataset.csv"), index=False)
    with open(os.path.join(d, "label_list.json"), "w", encoding="utf-8") as f:
        json.dump(LABELS, f)
    fr = os.path.join(root, "toy-frames")
    os.makedirs(fr, exist_ok=True)
    pd.DataFrame({"video_id": df["video_id"],
                  "media_type": np.where(rng.random(len(df)) < 0.2, "slideshow", "video")}).to_csv(
        os.path.join(fr, "frames_manifest.csv"), index=False)
    speech = rng.random(len(df)) < 0.7
    pd.DataFrame({"video_id": df["video_id"],
                  "transcript_raw": np.where(speech, "xin chào mọi người hôm nay mình làm video", ""),
                  "transcript_status": np.where(speech, "ok", "empty_or_music"),
                  "asr_model": "vinai/PhoWhisper-medium"}).to_csv(os.path.join(d, "transcript_v2.csv"), index=False)
    has_ocr = rng.random(len(df)) < 0.5
    pd.DataFrame({"video_id": df["video_id"], "ocr_raw": np.where(has_ocr, "Chữ trên video ||| khuyến mãi", ""),
                  "ocr_status": "ok"}).to_csv(os.path.join(d, "ocr_v2.csv"), index=False)
    return d


def fake_features(ctx: Ctx, seed: int = 0) -> None:
    """Thay mọi bộ tạo đặc trưng của ``ctx.feat`` bằng embedding giả (cùng tên, cùng dạng 2D / 3D)."""
    Y = ctx.data.Y
    n = len(Y)
    cre = pd.factorize(ctx.data.creator)[0]

    def emb(name: str, dim: int, signal: float = 0.25) -> np.ndarray:
        r = np.random.default_rng([seed, zlib.crc32(name.encode())])
        W = r.normal(size=(Y.shape[1], dim))
        C = r.normal(size=(cre.max() + 1, dim))
        return (signal * Y @ W + 0.6 * C[cre] + r.normal(size=(n, dim))).astype(np.float32)

    feat = ctx.feat
    for name, dim in DIMS.items():
        feat._makers[name] = (lambda nm=name, d=dim: emb(nm, d))
    feat._makers["TXT"] = lambda: np.hstack([feat.get("T_cap"), feat.get("T_asr")])
    feat._makers["TXT_NH"] = lambda: np.hstack([feat.get("T_caponly"), feat.get("T_asr")])

    def seq(name, base, steps):
        def fn():
            r = np.random.default_rng([seed, zlib.crc32(name.encode())])
            X = feat.get(base)[:, None, :] + 0.5 * r.normal(size=(n, steps, feat.get(base).shape[1]))
            X[r.random((n, steps)) < 0.2] = 0  # padding / frame thiếu
            return X.astype(np.float16)
        return fn

    feat._makers["T_cap_tok"] = seq("T_cap_tok", "T_cap", N_TOK)
    feat._makers["V_frames_seq"] = seq("V_frames_seq", "VIS", N_FR)
