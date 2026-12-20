"""Bảng tổng hợp mọi cấu hình và chọn FINAL (cell 44)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from model import specs
from model.experiments._util import tables

if TYPE_CHECKING:
    from model.context import Ctx


def run(ctx: Ctx):
    r = ctx.store.all_rows()
    names = [e for e in dict.fromkeys(r["exp"]) if "kiểm tra tái lập" not in e]
    tables(ctx, names, "ablation_%s.csv")
    r.to_csv(ctx.path("ablation_raw.csv"), index=False, encoding="utf-8-sig")
    ctx.written.append("ablation_raw.csv")
    logger.info("FINAL: {}", specs.resolve_final(ctx))
