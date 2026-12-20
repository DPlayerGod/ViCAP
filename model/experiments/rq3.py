"""RQ3: creator mới, thiếu modality, nhóm con (cell 37)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from model import specs
from model.experiments._util import run_specs
from model.metrics import macro_p
from model.store import oof

if TYPE_CHECKING:
    from model.context import Ctx

MISS = ["B2 z-score + concat", "M1 z-score concat + moddrop", "G gated fusion", "M2 gated + moddrop",
        "L late fusion (w tune val)"]
SUB = ["B2 z-score + concat", "G gated fusion", "M2 gated + moddrop"]


def subgroups(ctx: Ctx, name: str, scheme: str) -> dict:
    df, Y = ctx.data.df, ctx.data.Y
    R, P, D = oof(ctx, name, scheme)
    masks = {"tất cả": np.ones(len(R), bool),
             **{f"media={m}": (df["media_type"].values[R] == m) for m in df["media_type"].unique()},
             "không ASR": (df["transcript_clean"].values[R] == ""),
             "có ASR": (df["transcript_clean"].values[R] != ""),
             "không OCR": (df["ocr_text"].values[R] == "")}
    return {k: (macro_p(Y[R][m], D[m]) if m.sum() >= 20 else np.nan) for k, m in masks.items()} | {
        "n " + k: int(m.sum()) for k, m in masks.items()}


def run(ctx: Ctx):
    cfg = ctx.cfg
    run_specs(ctx, specs.rq3(cfg.moddrop_p))

    r = ctx.store.all_rows()
    gen = r.groupby(["exp", "scheme"])["macro"].mean().unstack()
    gen["Δ creator − video"] = gen["creator"] - gen["video"]
    ctx.show(gen.loc[list(dict.fromkeys(r["exp"]))].round(3), "rq3_generalization.csv")

    miss = r[r["exp"].isin([cfg.base] + MISS)].groupby(["scheme", "exp"], sort=False)[
        ["macro", "macro_noT", "macro_noV"]].mean()
    ctx.show(miss.round(3), "rq3_missing_modality.csv")

    cols = {(n, s): subgroups(ctx, n, s) for s in cfg.schemes for n in [cfg.base] + SUB if (n, s) in ctx.store}
    if cols:
        ctx.show(pd.DataFrame(cols).T.round(3), "rq3_subgroups.csv")
