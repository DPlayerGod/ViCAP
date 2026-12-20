"""Attention pooling trên token caption và 8 frame (cell 41–42), góp ý của thầy hướng dẫn.

Mọi cấu hình dùng cùng tháp chiếu và head của P1 (chiếu tuyến tính, λ tốt nhất), chỉ thay cách gộp token / frame.
AP0 (TB trong model sau LayerNorm) là đối chứng để tách hiệu ứng LayerNorm khỏi trọng số attention học được.
Phần 9b đọc trọng số attention (seed đầu, CV video) để giải thích model.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger

from model import specs
from model.experiments._util import run_specs, tables

if TYPE_CHECKING:
    from model.context import Ctx


def attn_oof(ctx: Ctx, name: str, k: int, scheme: str = "video"):
    R = np.concatenate([sp["test"] for sp in ctx.folds[scheme]])
    A = np.concatenate([fo["ex_te"][f"attn{k}"] for fo in ctx.store[(name, scheme)]["folds"]])
    return R, A


def frames_by_label(ctx: Ctx) -> None:
    """(a) trọng số TB theo vị trí frame cho từng nhãn; 1/8 = không ưu tiên frame nào. Cần ``V_frames_seq``."""
    Y, labels = ctx.data.Y, ctx.data.label_list
    R, A = attn_oof(ctx, "AP1-V P1 + attention 8 frame", 1)
    V = ctx.feat.get("V_frames_seq")
    n_fr = np.maximum((np.abs(V[R]).sum(-1) > 0).sum(1), 1)
    ent = -(A * np.log(np.clip(A, 1e-9, 1))).sum(1) / np.log(np.maximum(n_fr, 2))  # 1 = chia đều
    fr = pd.DataFrame(A, columns=[f"f{k}" for k in range(A.shape[1])])
    fr_lab = pd.DataFrame({lab: fr[Y[R, j] == 1].mean() for j, lab in enumerate(labels)}).T
    fr_lab["entropy chuẩn hoá"] = [ent[Y[R, j] == 1].mean() for j in range(len(labels))]
    ctx.show(fr_lab.sort_values("entropy chuẩn hoá").round(3), "attn_frames_by_label.csv")


def tokens_by_label(ctx: Ctx) -> None:
    """(b) token caption được chú ý nhiều nhất theo nhãn (trọng số TB, token xuất hiện ≥ 5 video)."""
    from transformers import AutoTokenizer

    from vicap.features.text import word_segment

    df, Y, labels = ctx.data.df, ctx.data.Y, ctx.data.label_list
    tk = AutoTokenizer.from_pretrained(ctx.cfg.text_model)
    R, A = attn_oof(ctx, "AP1-T P1 + attention token caption", 0)
    stop = {tk.cls_token, tk.sep_token, tk.pad_token, tk.unk_token}
    tok_rows = []
    for r, a in zip(R, A, strict=True):
        toks = tk.convert_ids_to_tokens(tk(word_segment(df["caption_hashtag"].iat[r]), truncation=True,
                                           max_length=ctx.cfg.tok_max_len)["input_ids"])
        for t, w in zip(toks, a[:len(toks)], strict=False):
            t = t.replace("@@", "")
            if t not in stop and re.search(r"[^\W\d_]", t):
                tok_rows.append((r, t.lower(), float(w)))
    tw = pd.DataFrame(tok_rows, columns=["row", "token", "w"])
    top = {}
    for j, lab in enumerate(labels):
        g = tw[tw["row"].isin(R[Y[R, j] == 1])].groupby("token")["w"].agg(["mean", "count"])
        g = g[g["count"] >= 5].sort_values("mean", ascending=False).head(8)
        top[lab] = ", ".join("%s (%.2f)" % (t, w) for t, w in g["mean"].items())  # noqa: UP031
    ctx.show(pd.Series(top, name="top token").to_frame(), "attn_tokens_by_label.csv")


def run(ctx: Ctx):
    cfg = ctx.cfg
    if not cfg.run_attn_pool:
        return "bỏ qua: run_attn_pool=False"
    lam = specs.best_lambda(ctx)
    p1_ref = specs.p1_name(lam)
    ATTN = specs.attn(lam)
    run_specs(ctx, ATTN)
    tables(ctx, [p1_ref] + list(ATTN), "attn_pool_%s.csv", base=p1_ref)

    r = ctx.store.all_rows()
    p = r[r["exp"].isin(list(ATTN))].groupby(["exp", "scheme"])["macro"].mean().unstack()
    diff = {k.split()[0]: {s: round(p.loc[k, s] - p.loc[c, s], 4) for s in cfg.schemes}
            for k, c in specs.AP_CONTROLS.items() if k in p.index and c in p.index}
    logger.info("Attention − đối chứng TB cùng kiến trúc (macro-F1): {}", diff)

    if ("AP1-V P1 + attention 8 frame", "video") in ctx.store and ctx.feat.has("V_frames_seq"):
        frames_by_label(ctx)
    if cfg.attn_token_report and ("AP1-T P1 + attention token caption", "video") in ctx.store:
        try:
            tokens_by_label(ctx)
        except OSError as e:  # không tải được tokenizer (offline)
            logger.warning("bỏ (b) token theo nhãn: {}", e)
