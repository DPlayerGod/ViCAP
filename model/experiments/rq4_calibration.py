"""RQ4: calibration xác suất (cell 50).

Calibrator fit trên val từng fold, áp lên test fold đó: không hiệu chỉnh, temperature scaling, Platt từng nhãn.
Phương pháp dùng cho hồ sơ creator (RQ5) = NLL thấp nhất trên CV creator của FINAL, bỏ Platt (overfit val nhỏ).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger

from model import specs
from model.experiments._util import need, plt
from model.metrics import mean_ap, sig

if TYPE_CHECKING:
    from model.context import Ctx

CAL_METHODS = ["none", "temperature", "platt"]


def bce(P, Yt) -> float:
    P = np.clip(P, 1e-6, 1 - 1e-6)
    return float(-(Yt * np.log(P) + (1 - Yt) * np.log(1 - P)).mean())


def ece(P, Yt, bins: int = 15) -> float:
    p, y = P.ravel(), Yt.ravel()
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum((b == k).mean() * abs(p[b == k].mean() - y[b == k].mean()) for k in range(bins)
                     if (b == k).any()))


def fit_cal(method: str, Lv: np.ndarray, Yv: np.ndarray):
    if method == "none":
        return lambda Z: sig(Z)
    if method == "temperature":
        from scipy.optimize import minimize_scalar

        T = minimize_scalar(lambda t: bce(sig(Lv / t), Yv), bounds=(0.05, 20), method="bounded").x
        return lambda Z, T=T: sig(Z / T)
    if method == "platt":  # a_j·z + b_j từng nhãn: sửa được cả độ lệch do pos_weight
        from sklearn.linear_model import LogisticRegression

        ab = []
        for j in range(Lv.shape[1]):
            if 0 < Yv[:, j].sum() < len(Yv):
                lr = LogisticRegression(C=1.0).fit(Lv[:, j:j + 1], Yv[:, j])
                ab.append((lr.coef_[0, 0], lr.intercept_[0]))
            else:
                ab.append((1.0, 0.0))
        a, b = np.array(ab).T
        return lambda Z, a=a, b=b: sig(Z * a + b)
    raise ValueError(method)


def calibrated_oof(ctx: Ctx, name: str, scheme: str) -> dict[str, np.ndarray]:
    """Fit calibrator trên val từng fold, áp lên test fold đó -> xác suất OOF theo từng phương pháp."""
    Y, L = ctx.data.Y, ctx.data.L
    P = {m: np.full((len(ctx.data.df), L), np.nan) for m in CAL_METHODS}
    for sp, fo in zip(ctx.folds[scheme], ctx.store[(name, scheme)]["folds"], strict=True):
        for m in CAL_METHODS:
            P[m][sp["test"]] = fit_cal(m, fo["Lv"], Y[sp["val"]])(fo["Lt"])
    return P


def cal_for(ctx: Ctx, name: str, scheme: str) -> dict[str, np.ndarray]:
    cache = ctx.shared.setdefault("cal", {})
    if (name, scheme) not in cache:
        cache[(name, scheme)] = calibrated_oof(ctx, name, scheme)
    return cache[(name, scheme)]


def cal_method(ctx: Ctx) -> str:
    if "cal_method" not in ctx.shared:
        run(ctx)
    return ctx.shared["cal_method"]


def run(ctx: Ctx):
    cfg, Y, EL, L = ctx.cfg, ctx.data.Y, ctx.data.EL, ctx.data.L
    final = specs.resolve_final(ctx)
    names = list(dict.fromkeys([cfg.base, final]))
    need(ctx, *names, schemes=tuple(cfg.schemes))
    rows = []
    for scheme in cfg.schemes:
        for name in names:
            Pc = cal_for(ctx, name, scheme)
            for m in CAL_METHODS:
                P = Pc[m][EL]
                rows.append({"exp": name, "scheme": scheme, "calib": m,
                             "ECE pooled": ece(P, Y[EL]),
                             "ECE classwise": np.mean([ece(P[:, j], Y[EL][:, j]) for j in range(L)]),
                             "Brier": float(((P - Y[EL]) ** 2).mean()), "NLL": bce(P, Y[EL]),
                             "mAP": mean_ap(Y[EL], P)})
    cal = pd.DataFrame(rows).set_index(["scheme", "exp", "calib"])
    ctx.show(cal.round(4), "rq4_calibration.csv")
    ctx.shared["cal_method"] = cal.sort_index().xs(("creator", final)).drop("platt")["NLL"].idxmin()
    logger.info("Phương pháp calibrate chọn cho hồ sơ (NLL thấp nhất, bỏ Platt, CV creator): {}",
                ctx.shared["cal_method"])

    P_ = plt()
    fig, axes = P_.subplots(1, len(cfg.schemes), figsize=(5.5 * len(cfg.schemes), 5))
    for ax, scheme in zip(np.atleast_1d(axes), cfg.schemes, strict=True):
        for m in CAL_METHODS:
            p, y = cal_for(ctx, final, scheme)[m][EL].ravel(), Y[EL].ravel()
            b = np.minimum((p * 10).astype(int), 9)
            xs = [p[b == k].mean() for k in range(10) if (b == k).sum() >= 10]
            ys = [y[b == k].mean() for k in range(10) if (b == k).sum() >= 10]
            ax.plot(xs, ys, "o-", label=m)
        ax.plot([0, 1], [0, 1], "--", c="gray")
        ax.set_title(f"Reliability — {final}\nCV theo {scheme}", fontsize=9)
        ax.set_xlabel("xác suất dự đoán")
        ax.set_ylabel("tỉ lệ dương thực tế")
        ax.legend()
    ctx.savefig(fig, "rq4_reliability.png")
