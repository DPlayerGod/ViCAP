"""Xuất dự đoán OOF của FINAL trên CV theo creator (cell 81 của notebook): ``video_predictions.csv``.

Mỗi video được dự đoán bởi model chưa thấy creator của nó; phần hệ thống dùng file này làm dự đoán ban đầu cho các
video của bộ dữ liệu. File có username: dữ liệu riêng tư, chỉ nằm trong ``work_dir``.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pandas as pd
from loguru import logger

from model import specs
from model.store import oof

if TYPE_CHECKING:
    from model.context import Ctx

FILE = "video_predictions.csv"


def export_predictions(ctx: Ctx) -> str:
    final, labels = specs.resolve_final(ctx), ctx.data.label_list
    R, P, D = oof(ctx, final, "creator")
    rows = []
    for k, i in enumerate(R):
        preds = [{"label": labels[j], "confidence": float(P[k, j])} for j in range(len(labels)) if D[k, j] == 1]
        rows.append({"video_id": str(ctx.data.vids[i]), "username": ctx.data.creator[i], "model": final,
                     "prediction_source": "creator_disjoint_oof",
                     "predicted_labels": json.dumps(preds, ensure_ascii=False)})
    out = pd.DataFrame(rows)
    if not out["video_id"].is_unique:
        raise AssertionError("video_id trùng trong OOF")
    out.to_csv(ctx.path(FILE), index=False, encoding="utf-8-sig")
    ctx.written.append(FILE)
    logger.info("{}: {} video", FILE, len(out))
    return ctx.path(FILE)
