"""Kiểm tra fold theo creator: nhãn nào thiếu video / thiếu kênh ở train của một fold (cell 26)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from loguru import logger

if TYPE_CHECKING:
    from model.context import Ctx


def fold_check(ctx: Ctx, scheme: str = "creator") -> pd.DataFrame:
    Y, C = ctx.data.Y, ctx.data.creator
    rows = []
    for f, sp in enumerate(ctx.folds[scheme]):
        for j, lab in enumerate(ctx.data.label_list):
            r = {"fold": f, "nhãn": lab}
            for part in ("train", "val", "test"):
                pos = sp[part][Y[sp[part], j] == 1]
                r[part], r["kênh " + part] = len(pos), len(set(C[pos]))
            rows.append(r)
    return pd.DataFrame(rows)


def run(ctx: Ctx):
    Y, C, EL, L = ctx.data.Y, ctx.data.creator, ctx.data.EL, ctx.data.L
    fc = fold_check(ctx)
    g = fc.groupby("nhãn", sort=False)
    tbl = pd.DataFrame({
        "video": Y[EL].sum(0).astype(int),
        "kênh": [len(set(C[EL][Y[EL, j] == 1])) for j in range(L)],
        "train min (video)": g["train"].min().values,
        "train min (kênh)": g["kênh train"].min().values,
        "số fold có ở test": fc.assign(c=fc["test"] > 0).groupby("nhãn", sort=False)["c"].sum().values,
        "test min (video)": g["test"].min().values,
        "fold lớn nhất (% video)": (g["test"].max().values / Y[EL].sum(0)).round(2),
        "kênh lớn nhất (% video)": (pd.DataFrame(Y[EL].astype(int)).groupby(C[EL]).sum().max(axis=0).values
                                   / Y[EL].sum(0)).round(2),
    }, index=ctx.data.label_list).sort_values("kênh")
    ctx.show(tbl, "fold_check_creator.csv")
    bad = fc[(fc["train"] < 10) | (fc["kênh train"] < 2)]
    logger.info("Fold–nhãn có train < 10 video hoặc < 2 kênh: {}/{}", len(bad), len(fc))
    logger.info("Có ở test nhưng KHÔNG có ở train: {}", int(((fc["train"] == 0) & (fc["test"] > 0)).sum()))
