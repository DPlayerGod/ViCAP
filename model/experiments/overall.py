"""Chỉ số tổng hợp trên OOF gộp của CV theo creator (bảng ``tab:c5-overall`` và hình nhầm nhãn của chương 5).

Không có trong notebook; thêm sau để trả lời "mức lỗi chung". Mỗi video được dự đoán bởi mô hình chưa thấy creator
của nó (xác suất TB 3 seed, ngưỡng tune trên val từng fold như hàm ``oof``).

- macro-F1 và CI95: ``Bootstrap.boot`` (seed ``cfg.seed``), giống ``r1_by_media_type.csv``.
- micro-F1, Hamming Loss và CI95: bootstrap theo creator riêng, ``default_rng(0)``, ``B = b_boot`` (đúng cách đã
  tính số trong luận văn).
- Đúng hoàn toàn tập nhãn, số quyết định sai TB mỗi video.
- Ma trận nhầm (nhãn thật bị sót -> bị đoán thừa thành) của P1: ``confusion_creator_P1.csv`` + hình.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, hamming_loss

from model import specs
from model.experiments._util import need, plt
from model.experiments.errors import confusion_counts
from model.metrics import exact_match, macro_p
from model.stats import Bootstrap
from model.store import oof, oof_dec

if TYPE_CHECKING:
    from model.context import Ctx

OVERALL_SEED = 0


def overall_row(ctx: Ctx, bs: Bootstrap, name: str) -> dict:
    Y, C = ctx.data.Y, ctx.data.creator
    R, _, D = oof(ctx, name, "creator")
    Yt = Y[R].astype(int)
    cr = C[R]
    ucr = np.unique(cr)
    idx = {c: np.where(cr == c)[0] for c in ucr}
    rng = np.random.default_rng(OVERALL_SEED)
    hb, mb = [], []
    for _ in range(ctx.cfg.b_boot):
        s = np.concatenate([idx[c] for c in rng.choice(ucr, len(ucr))])
        hb.append(hamming_loss(Yt[s], D[s]))
        mb.append(f1_score(Yt[s], D[s], average="micro", zero_division=0))
    b = bs.boot(oof_dec(ctx, name))
    return {"exp": name, "n video": len(R), "n creator": len(ucr),
            "macro-F1": round(macro_p(Yt, D), 4), "macro CI95": b["CI95"],
            "micro-F1": round(f1_score(Yt, D, average="micro", zero_division=0), 4),
            "micro CI95": "[%.3f, %.3f]" % (np.percentile(mb, 2.5), np.percentile(mb, 97.5)),  # noqa: UP031
            "Hamming": round(hamming_loss(Yt, D), 4),
            "Hamming CI95": "[%.4f, %.4f]" % (np.percentile(hb, 2.5), np.percentile(hb, 97.5)),  # noqa: UP031
            "đúng hoàn toàn": round(exact_match(Yt, D), 4),
            "sai TB / video": round(float((Yt != D).sum(1).mean()), 3)}


def confusion(ctx: Ctx, name: str) -> None:
    labels, Y = ctx.data.label_list, ctx.data.Y
    R, _, D = oof(ctx, name, "creator")
    Yt = Y[R].astype(int)
    Cm = confusion_counts(Yt, D).astype(int)
    ctx.show(pd.DataFrame(Cm, index=labels, columns=labels), "confusion_creator_P1.csv")
    r = Cm / np.clip(Yt.sum(0)[:, None], 1, None) * 100
    L = len(labels)
    fig, ax = plt().subplots(figsize=(11, 10))
    im = ax.imshow(r, cmap="Blues", vmin=0)
    ax.set_xticks(range(L))
    ax.set_yticks(range(L))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=12)
    ax.set_yticklabels(labels, fontsize=12)
    for i in range(L):
        for j in range(L):
            if Cm[i, j] >= 3:
                ax.text(j, i, f"{r[i, j]:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if r[i, j] > 8 else "black")
    ax.set_xlabel("Bị đoán thừa thành nhãn", fontsize=13)
    ax.set_ylabel("Nhãn thật bị bỏ sót", fontsize=13)
    cb = fig.colorbar(im, fraction=0.04)
    cb.set_label("% video của nhãn thật", fontsize=12)
    ctx.savefig(fig, "error_confusion_creator.png", dpi=200)


def run(ctx: Ctx):
    p1, base = specs.resolve_final(ctx), ctx.cfg.base
    need(ctx, p1, base)
    bs = Bootstrap(ctx)
    rows = [overall_row(ctx, bs, n) for n in dict.fromkeys([p1, base])]
    ctx.show(pd.DataFrame(rows).set_index("exp"), "overall_metrics.csv")
    confusion(ctx, p1)
