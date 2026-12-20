"""RQ5: hồ sơ creator (cell 52–53).

Dùng OOF của CV theo creator: mọi video được dự đoán bởi model **chưa thấy** creator đó. Hồ sơ = TB trên các video
của creator (bỏ nhãn trong ``profile_exclude``), so với hồ sơ từ nhãn thật: MAE, top-1 (argmax dự đoán thuộc nhóm
nhãn trội của hồ sơ thật), cosine.

- (a) toàn bộ video của creator (≥ 3 video);
- (b) độ ổn định theo số video k (lấy mẫu ``n_resample`` lần / (creator, k), seed cố định);
- kiểm tra creator nhỏ (< 5 video) có làm méo CV theo creator không.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from model import specs
from model.experiments._util import need, plt
from model.experiments.rq4_calibration import cal_for, cal_method
from model.store import oof

if TYPE_CHECKING:
    from model.context import Ctx


@dataclass
class ProfileSetup:
    PJ: list[int]
    by_creator: pd.Series  # creator -> mảng chỉ số dòng (video có nhãn)
    K_MIN: int
    big: list[np.ndarray]

    def prof(self, M: np.ndarray, rows) -> np.ndarray:
        return M[rows][:, self.PJ].mean(0)


def compare(p: np.ndarray, t: np.ndarray) -> dict:
    """MAE trên các nhãn, top-1 đúng (argmax dự đoán thuộc nhóm nhãn trội của hồ sơ thật), cosine."""
    return {"MAE": float(np.abs(p - t).mean()), "top1": float(t[np.argmax(p)] == t.max()),
            "cos": float(p @ t / (np.linalg.norm(p) * np.linalg.norm(t) + 1e-12))}


def setup(ctx: Ctx) -> ProfileSetup:
    if "profile" not in ctx.shared:
        EL, C = ctx.data.EL, ctx.data.creator
        PJ = [j for j, lab in enumerate(ctx.data.label_list) if lab not in ctx.cfg.profile_exclude]
        by_creator = pd.Series(EL).groupby(C[EL]).apply(np.array)
        K_MIN = 10 if (by_creator.apply(len) >= 10).sum() >= 10 else 5
        big = [rows for rows in by_creator if len(rows) >= K_MIN]
        ctx.shared["profile"] = ProfileSetup(PJ, by_creator, K_MIN, big)
    return ctx.shared["profile"]


def run(ctx: Ctx):
    cfg, df, Y, L, EL, C = ctx.cfg, ctx.data.df, ctx.data.Y, ctx.data.L, ctx.data.EL, ctx.data.creator
    final = specs.resolve_final(ctx)
    need(ctx, final, cfg.base, schemes=tuple(cfg.schemes))
    S = setup(ctx)
    cm = cal_method(ctx)
    _, _, D_oof = oof(ctx, final, "creator")
    R_oof = np.concatenate([sp["test"] for sp in ctx.folds["creator"]])
    HARD = np.full((len(df), L), np.nan)
    HARD[R_oof] = D_oof
    cal = cal_for(ctx, final, "creator")
    SRC = {f"TB xác suất ({cm})": cal[cm], "TB xác suất thô": cal["none"], "tỉ lệ quyết định cứng": HARD}

    # (a) hồ sơ từ toàn bộ video của creator
    full = []
    for c, rows in S.by_creator.items():
        if len(rows) >= 3:
            t = S.prof(Y, rows)
            for s, M in SRC.items():
                full.append({"cách gộp": s, "creator": c, **compare(S.prof(M, rows), t)})
    full = pd.DataFrame(full)
    ctx.show(full.groupby("cách gộp")[["MAE", "top1", "cos"]].agg(["mean", "std"]).round(3), "rq5_full_profile.csv")

    # (b) độ ổn định theo số video k
    KS = [k for k in (1, 2, 3, 4, 5, 7, 10, 15, 20) if k <= S.K_MIN]
    rng = np.random.default_rng(cfg.seed)
    stab = []
    for ci, rows in enumerate(S.big):
        t = S.prof(Y, rows)
        for k in KS:
            for _ in range(cfg.n_resample):
                sub = rng.choice(rows, k, replace=False)
                for s, M in {**SRC, "oracle: nhãn thật của k video": Y}.items():
                    stab.append({"cách gộp": s, "creator": ci, "k": k, **compare(S.prof(M, sub), t)})
    stab = pd.DataFrame(stab)
    curve = stab.groupby(["cách gộp", "k", "creator"])[["MAE", "top1"]].mean().groupby(["cách gộp", "k"]).mean()
    ctx.show(curve["MAE"].unstack(0).round(4), "rq5_stability_mae.csv")
    ctx.show(curve["top1"].unstack(0).round(3), "rq5_stability_top1.csv")

    fig, axes = plt().subplots(1, 2, figsize=(12, 4.5))
    for s in curve.index.get_level_values(0).unique():
        c = curve.loc[s]
        st = "--" if s.startswith("oracle") else "-"
        axes[0].plot(c.index, c["MAE"], "o" + st, label=s)
        axes[1].plot(c.index, c["top1"], "o" + st, label=s)
    axes[0].set(xlabel="k video", ylabel="MAE hồ sơ (k video) vs hồ sơ thật (mọi video)", title="Sai số hồ sơ theo k")
    axes[1].set(xlabel="k video", ylabel="tỉ lệ đúng nhãn trội", title="Top-1 theo k")
    axes[0].legend(fontsize=8)
    ctx.savefig(fig, "rq5_stability.png")

    # creator nhỏ (< 5 video, chủ yếu gom khi gán Others) có làm méo CV theo creator không?
    oj = ctx.data.others_j
    if oj is None:
        return
    n_vid = pd.Series(C[EL]).value_counts()
    small = np.isin(C, n_vid[n_vid < 5].index)
    no_oth = [j for j in range(L) if j != oj]

    def macro_sub(Yt, D, mask, labs):
        Ys, Ds = Yt[mask][:, labs], D[mask][:, labs]
        present = np.where(Ys.sum(0) > 0)[0]
        return f1_score(Ys, Ds, labels=present, average="macro", zero_division=0) if len(present) else np.nan

    rows = []
    for name in dict.fromkeys([cfg.base, final]):
        for scheme in cfg.schemes:
            R, P, D = oof(ctx, name, scheme)
            Yt, sm, allm = Y[R], small[R], np.ones(len(R), bool)
            rows.append({"exp": name, "scheme": scheme,
                         "macro (tất cả)": macro_sub(Yt, D, allm, list(range(L))),
                         "macro bỏ Others": macro_sub(Yt, D, allm, no_oth),
                         "chỉ creator lớn (≥5)": macro_sub(Yt, D, ~sm, list(range(L))),
                         "chỉ creator lớn, bỏ Others": macro_sub(Yt, D, ~sm, no_oth),
                         "F1 Others": f1_score(Yt[:, oj], D[:, oj], zero_division=0),
                         "F1 Others (creator nhỏ)": (f1_score(Yt[sm][:, oj], D[sm][:, oj], zero_division=0)
                                                     if sm.any() else np.nan)})
    ctx.show(pd.DataFrame(rows).set_index(["exp", "scheme"]).round(3), "check_small_creators.csv")
