"""17.4 Có nên đổi mô hình cuối? (cell 65)

Chỉ xét cấu hình xây trên P1 (``L P1 …``, ``E P1 …``). Tiêu chí: thắng ≥ 4/5 fold, Δ ≥ 0,01 và CI95 bootstrap theo
creator không chứa 0. Không đạt thì giữ P1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from model import specs
from model.stats import Bootstrap, table

if TYPE_CHECKING:
    from model.context import Ctx


def candidates(ctx: Ctx) -> list[str]:
    p1 = specs.p1_cv_spec(ctx)
    base = ctx.cfg.base
    loss_p1 = [n for n in specs.r_loss(p1, specs.rq1(base, [])[base]) if n.startswith("L P1")]
    enc = ctx.shared.get("r_enc") or [name for _, name, _, _ in specs.R_ENC_DEF]
    return [n for n in loss_p1 + enc if (n, "creator") in ctx.store]


def run(ctx: Ctx):
    p1 = specs.resolve_final(ctx)
    new = candidates(ctx)
    if not new:
        return "bỏ qua: chưa có cấu hình nào của 17.2 / 17.3"
    t = table(ctx, "creator", [p1] + new, base=p1)
    b = Bootstrap(ctx).table([(n, p1) for n in new], "r4_boot_all.csv")
    rows = []
    for n in new:
        wins = int(str(t.loc[n, "thắng (fold)"]).split("/")[0])
        d = float(t.loc[n, "Δ vs base"])
        lo = float(b.loc[(n, p1), "CI95 Δ"].strip("[]").split(",")[0])
        rows.append({"cấu hình": n, "Δ TB fold": round(d, 4), "thắng fold": t.loc[n, "thắng (fold)"],
                     "CI95 Δ (OOF)": b.loc[(n, p1), "CI95 Δ"],
                     "đổi mô hình?": "CÓ" if (wins >= 4 and d >= 0.01 and lo > 0) else "không"})
    ctx.show(pd.DataFrame(rows).set_index("cấu hình"), "r4_decision.csv")
