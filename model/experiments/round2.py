"""Đợt 2 (cell 55): kiểm tra tái lập, bỏ hashtag, P1 + moddrop, độ sâu bộ phân loại, nguồn phụ thuộc kênh."""

from __future__ import annotations

from typing import TYPE_CHECKING

from loguru import logger

from model import specs
from model.experiments._util import run_specs, tables
from model.store import run_cv

if TYPE_CHECKING:
    from model.context import Ctx

SRC = ["S chỉ caption", "S chỉ hashtag", "S chỉ caption (bỏ hashtag)", "S chỉ ASR", "S chỉ hình"]


def repro_check(ctx: Ctx) -> None:
    """Train lại A (cùng fold, cùng seed) rồi so với kết quả A đã lưu; lệch < 0,005 mỗi lần chạy là đạt."""
    base = ctx.cfg.base
    run_cv(ctx, specs.REPRO_NAME, specs.rq1(base, [])[base], schemes=["video"])
    if (specs.REPRO_NAME, "video") not in ctx.store or (base, "video") not in ctx.store:
        return
    r = ctx.store.all_rows().query("scheme == 'video'").set_index(["exp", "fold", "seed"])["macro"]
    d = (r.loc[specs.REPRO_NAME] - r.loc[base]).abs()
    logger.info("Tái lập A (CV video, {} lần chạy): lệch macro-F1 lớn nhất = {:.5f}, TB = {:.5f} -> {}", len(d),
                d.max(), d.mean(), "OK" if d.max() < 0.005 else "LỆCH > 0.005: kiểm tra lại seed / fold / embedding")


def run(ctx: Ctx):
    cfg = ctx.cfg
    repro_check(ctx)
    lam = specs.best_lambda(ctx)
    p1 = specs.p1_name(lam)
    R2 = specs.r2(specs.rq1(cfg.base, [])[cfg.base], lam, cfg.moddrop_p)
    run_specs(ctx, R2)
    tables(ctx, [cfg.base, p1, "M1 z-score concat + moddrop"] + [n for n in R2 if not n.startswith("S")],
           "round2_vs_A_%s.csv")
    tables(ctx, [p1] + [n for n in R2 if n.startswith("R P1")], "round2_vs_P1_%s.csv", base=p1)

    r = ctx.store.all_rows()
    g = r[r["exp"].isin(SRC)].groupby(["exp", "scheme"])[["macro", "mAP"]].mean().unstack("scheme")
    g[("macro", "giảm")] = g[("macro", "creator")] - g[("macro", "video")]
    ctx.show(g.loc[[s for s in SRC if s in g.index]].round(3), "round2_source_shortcut.csv")
