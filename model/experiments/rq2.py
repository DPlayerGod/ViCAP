"""RQ2: ghép ở đâu, ghép thế nào (cell 34–35): late fusion, gated, GMU, aux head, attention fusion; trọng số cổng
theo nhãn / loại video."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger

from model import specs
from model.experiments._util import plt, run_specs, tables

if TYPE_CHECKING:
    from model.context import Ctx


def gate_by(ctx: Ctx, name: str, scheme: str = "video"):
    df, Y, L, EL = ctx.data.df, ctx.data.Y, ctx.data.L, ctx.data.EL
    R = np.concatenate([sp["test"] for sp in ctx.folds[scheme]])
    a = np.concatenate([fo["ex_te"]["gate"][:, 0] for fo in ctx.store[(name, scheme)]["folds"]])  # trọng số text
    s = pd.Series(np.nan, index=range(len(df)))
    s.iloc[R] = a
    lab = pd.DataFrame({"w_text TB": [s[Y[:, j] == 1].mean() for j in range(L)],
                        "std": [s[Y[:, j] == 1].std() for j in range(L)],
                        "n": Y[EL].sum(0).astype(int)}, index=ctx.data.label_list).sort_values("w_text TB")
    grp = pd.DataFrame({"w_text TB": {
        "tất cả": s[EL].mean(),
        **{f"media={m}": s[(df["media_type"] == m).values].mean() for m in df["media_type"].unique()},
        "có ASR": s[(df["transcript_clean"] != "").values].mean(),
        "không ASR": s[(df["transcript_clean"] == "").values].mean(),
        "có OCR": s[(df["ocr_text"] != "").values].mean(),
        "không OCR": s[(df["ocr_text"] == "").values].mean()}})
    return lab, grp


def run(ctx: Ctx):
    cfg = ctx.cfg
    lam = specs.best_lambda(ctx)
    R2 = specs.rq2(lam)
    run_specs(ctx, R2)
    tables(ctx, [cfg.base, "T text-only (T2)", "V vision-only (V2)", "D0 TwoTower λ=0"] + list(R2), "rq2_%s.csv")

    for n in R2:
        if n.startswith("L"):
            for scheme in cfg.schemes:
                if (n, scheme) in ctx.store:
                    logger.info("{} [{}] w_text theo fold (seed đầu): {}", n, scheme,
                                [float(fo["ex_te"]["w"][0]) for fo in ctx.store[(n, scheme)]["folds"]])

    P = plt()
    for gname in [n for n in R2 if n.startswith("G")]:
        if (gname, "video") not in ctx.store:
            continue
        lab, grp = gate_by(ctx, gname)
        tag = gname.split()[0].replace("+", "_")
        ctx.show(lab.round(3), f"rq2_gate_label_{tag}.csv")
        logger.info("{} — trọng số text theo nhóm\n{}", gname, grp.round(3).to_string())
        fig, ax = P.subplots(figsize=(6, 6))
        ax.barh(lab.index, lab["w_text TB"], xerr=lab["std"], color="#4C78A8")
        ax.axvline(0.5, ls="--", c="gray")
        ax.set_xlabel("trọng số text TB (gated)")
        ax.set_title(gname)
        ax.set_xlim(0, 1)
        ctx.savefig(fig, f"rq2_gate_{tag}.png")
