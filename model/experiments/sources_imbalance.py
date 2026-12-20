"""Ablation nguồn modality (caption, ASR, OCR, hình, TimeSformer) và mất cân bằng nhãn (cell 39)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from model import specs
from model.experiments._util import run_specs, tables

if TYPE_CHECKING:
    from model.context import Ctx


def with_tsf(ctx: Ctx) -> bool:
    """Notebook chỉ thêm cấu hình TimeSformer khi có ``V_tsf``. Ở đây: đã có kết quả, hoặc được train và có
    đặc trưng."""
    if all((n, s) in ctx.store for n in specs.TSF_NAMES for s in ctx.cfg.schemes):
        return True
    return ctx.cfg.allow_train and ctx.cfg.run_extra and ctx.feat.has("V_tsf")


def run(ctx: Ctx):
    cfg = ctx.cfg
    MODAB = specs.modab(with_tsf(ctx))
    run_specs(ctx, MODAB)
    tables(ctx, list(MODAB), "ablation_sources_%s.csv", base="S đủ 4 nguồn")

    IMB = specs.imb(specs.rq1(cfg.base, [])[cfg.base])
    run_specs(ctx, IMB)
    tables(ctx, [cfg.base] + list(IMB), "ablation_imbalance_%s.csv")
