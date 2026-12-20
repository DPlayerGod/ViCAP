"""17.2 Đợt 2: loss khác trên P1 và trên concat A (cell 63): BCE thô, focal, ASL, class-balanced, ZLPR.

λ của InfoNCE giữ nguyên; độ lớn của từng loss khác BCE nên tỉ lệ hai thành phần khác nhau.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from model import specs
from model.experiments._util import run_specs, tables
from model.stats import Bootstrap

if TYPE_CHECKING:
    from model.context import Ctx


def run(ctx: Ctx):
    cfg = ctx.cfg
    if not cfg.run_r2:
        return "bỏ qua: run_r2=False"
    p1, base = specs.resolve_final(ctx), cfg.base
    R_LOSS = specs.r_loss(specs.p1_cv_spec(ctx), specs.rq1(base, [])[base])
    loss_p1 = [n for n in R_LOSS if n.startswith("L P1")]
    loss_concat = [n for n in R_LOSS if n.startswith("L concat")]
    run_specs(ctx, R_LOSS)
    tables(ctx, [p1] + loss_p1, "r2_loss_%s.csv", base=p1)
    have = ctx.store.names()
    LC = [base] + [n for n in ("I BCE không pos_weight", "I focal γ=2") if n in have] + loss_concat
    tables(ctx, LC, "r2_loss_concat_%s.csv", base=base)
    Bootstrap(ctx).table([(n, p1) for n in loss_p1] + [(n, base) for n in LC if n != base], "r2_loss_boot.csv")
