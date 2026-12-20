"""17.3 Đợt 3: encoder khác cho P1 (cell 64): TimeSformer, CLIP-B/16 thay SigLIP2; ViSoBERT, mE5, BGE-M3, ASR đã
lọc thay PhoBERT. Encoder nào lỗi (tải model, hết bộ nhớ) thì bỏ, không làm hỏng cả đợt."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
from loguru import logger

from model import specs
from model.experiments._util import run_specs, tables
from model.features.cache import FeatureUnavailable
from model.stats import Bootstrap

if TYPE_CHECKING:
    from model.context import Ctx


def enc_specs(ctx: Ctx) -> dict[str, dict]:
    cfg = ctx.cfg
    p1 = specs.p1_cv_spec(ctx)
    out = {}
    for key, name, feat, slot in specs.R_ENC_DEF:
        wanted = cfg.run_extra if key == "tsf" else key in cfg.encoders
        if not wanted:
            continue
        done = all((name, s) in ctx.store for s in cfg.schemes)
        if done or (cfg.allow_train and ctx.feat.has(feat)):
            out[name] = specs.r_enc_spec(p1, feat, slot)
            ctx.feat.release_models()
    return out


def dims_table(ctx: Ctx, R_ENC: dict[str, dict]) -> None:
    try:
        f = ctx.feat
        dims = {"PhoBERT + SigLIP2 (P1)": (f.get("TXT").shape[1], f.get("VIS").shape[1])}
        dims.update({n: (f.get(s["mods"][0]).shape[1], f.get(s["mods"][1]).shape[1]) for n, s in R_ENC.items()})
    except FeatureUnavailable as e:
        logger.warning("bỏ bảng số chiều encoder: {}", e)
        return
    ctx.show(pd.DataFrame([{"cấu hình": n, "chiều text": d[0], "chiều hình": d[1]} for n, d in dims.items()]
                          ).set_index("cấu hình"), "r3_encoder_dims.csv")


def run(ctx: Ctx):
    if not ctx.cfg.run_r3:
        return "bỏ qua: run_r3=False"
    p1 = specs.resolve_final(ctx)
    R_ENC = enc_specs(ctx)
    ctx.shared["r_enc"] = list(R_ENC)
    run_specs(ctx, R_ENC)
    tables(ctx, [p1] + list(R_ENC), "r3_encoder_%s.csv", base=p1)
    Bootstrap(ctx).table([(n, p1) for n in R_ENC], "r3_encoder_boot.csv")
    dims_table(ctx, R_ENC)
