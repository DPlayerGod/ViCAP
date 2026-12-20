"""Các mục thực nghiệm của luận văn, mỗi file một mục của notebook, đều có ``run(ctx)``.

Thứ tự trong ``ORDER`` là thứ tự chạy của notebook; mục sau có thể dùng kết quả mục trước (qua ``ctx.store`` và
``ctx.shared``), nhưng mỗi mục tự tính lại phần mình cần nếu chạy riêng.

| Mục | File | Notebook | Bảng / hình chính |
|---|---|---|---|
| Kiểm tra fold | ``folds_check`` | 26 | ``fold_check_creator.csv`` |
| RQ1 | ``rq1`` | 28–32 | ``rq1_*.csv``, ``rq1_norm_factorial.png`` |
| RQ2 | ``rq2`` | 34–35 | ``rq2_*.csv``, ``rq2_gate_*.png`` |
| RQ3 | ``rq3`` | 37 | ``rq3_*.csv`` |
| Nguồn + mất cân bằng | ``sources_imbalance`` | 39 | ``ablation_sources_*``, ``ablation_imbalance_*`` |
| Attention pooling | ``attention_pooling`` | 41–42 | ``attn_*.csv`` |
| Tổng hợp | ``summary`` | 44 | ``ablation_{video,creator}.csv``, ``ablation_raw.csv`` |
| Phân tích lỗi | ``errors`` | 46–48 | ``error_*.csv``, ``hard_labels_*.csv`` |
| RQ4 | ``rq4_calibration`` | 50 | ``rq4_calibration.csv`` |
| RQ5 | ``rq5_profile`` | 52–53 | ``rq5_*.csv``, ``check_small_creators.csv`` |
| Đợt 2 (cũ) | ``round2`` | 55 | ``round2_*.csv`` |
| Zero-shot | ``zeroshot`` | 57–59 | ``zeroshot_*.csv`` |
| 17.1 | ``r1_validity`` | 61–62 | ``r1_*.csv`` |
| 17.2 | ``r2_loss`` | 63 | ``r2_loss_*.csv`` |
| 17.3 | ``r3_encoder`` | 64 | ``r3_encoder_*.csv`` |
| 17.4 | ``r4_decision`` | 65 | ``r4_*.csv`` |
| Tổng quan (mới) | ``overall`` | — | ``overall_metrics.csv``, ``confusion_creator_P1.csv`` |
| Đồng thuận (mới) | ``agreement`` | — | ``agreement_kappa*.csv`` |
| RQ6 (mới) | ``rq6_new_creators`` | — | ``rq6_*.csv`` |
"""

from __future__ import annotations

import importlib
import time
import traceback
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from model.context import Ctx

ORDER = ["folds_check", "rq1", "rq2", "rq3", "sources_imbalance", "attention_pooling", "summary", "errors",
         "rq4_calibration", "rq5_profile", "round2", "zeroshot", "r1_validity", "r2_loss", "r3_encoder",
         "r4_decision", "overall", "agreement", "rq6_new_creators"]


def get(name: str):
    if name not in ORDER:
        raise KeyError(f"không có mục {name!r}; chọn trong: {', '.join(ORDER)}")
    return importlib.import_module(f"model.experiments.{name}")


def run(ctx: Ctx, names: list[str], strict: bool = False) -> dict[str, str]:
    """Chạy lần lượt; một mục lỗi không dừng các mục sau (trừ khi ``strict``). Trả {mục: ok | bỏ qua: … | lỗi: …}."""
    status: dict[str, str] = {}
    for n in names:
        t0 = time.time()
        logger.info("══════ {} ══════", n)
        try:
            msg = get(n).run(ctx)
            status[n] = msg if isinstance(msg, str) else "ok"
        except Exception as e:
            if strict:
                raise
            logger.error("[{}] lỗi: {}\n{}", n, e, traceback.format_exc())
            status[n] = f"lỗi: {type(e).__name__}: {e}"
        logger.info("[{}] {} ({:.1f} s)", n, status[n], time.time() - t0)
    return status
