"""RQ1: hiệu chỉnh hai không gian text / hình (cell 28–32).

1. Bảng RQ1: text-only, vision-only, concat thô (A), scale RMS / z-score + concat (B1, B2), FusionHead (C),
   TwoTower λ=0 (D0) và TwoTower + InfoNCE với từng λ (D).
2. Alignment có kéo hai không gian lại gần không (cos cặp đúng, R@1 text→hình) và chọn λ tốt nhất theo val.
3. Bằng chứng về thang đo: đầu vào (cần embedding), đóng góp vào lớp ẩn đầu (cần train lại), sau tháp chiếu.
4. Độ sâu tháp chiếu (P1 = chiếu tuyến tính) và InfoNCE bỏ âm cùng creator.
5. Thiết kế giai thừa chuẩn hoá × kiến trúc.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger

from model import specs
from model.experiments._util import plt, run_specs, tables
from model.features.cache import FeatureUnavailable
from model.stats import holm
from model.train import fit_predict, prep

if TYPE_CHECKING:
    from model.context import Ctx


def align_diag(ctx: Ctx, name: str, scheme: str = "video") -> pd.Series:
    res = []
    for fo in ctx.store[(name, scheme)]["folds"]:
        zt, zv = fo["ex_te"]["zt"], fo["ex_te"]["zv"]
        zt = zt / np.linalg.norm(zt, axis=1, keepdims=True)
        zv = zv / np.linalg.norm(zv, axis=1, keepdims=True)
        S = zt @ zv.T
        n = len(S)
        rank = (S > np.diag(S)[:, None]).sum(1)  # hạng của hình đúng khi truy vấn bằng text
        res.append([np.diag(S).mean(), (S.sum() - np.trace(S)) / (n * n - n), (rank < 1).mean(), (rank < 5).mean(),
                    1 / n])
    return pd.Series(np.mean(res, 0), index=["cos cặp đúng", "cos cặp ngẫu nhiên", "R@1 text→hình", "R@5",
                                             "R@1 ngẫu nhiên"])


def align_table(ctx: Ctx, names: list[str], fname: str) -> None:
    names = [n for n in names if (n, "video") in ctx.store]
    if names:
        ctx.show(pd.DataFrame({n: align_diag(ctx, n) for n in names}).T.round(3), fname)


def scale_evidence(ctx: Ctx, R1: dict, d_names: list[str]) -> None:
    cfg, base = ctx.cfg, ctx.cfg.base
    sp0 = ctx.folds["video"][0]

    def rms(X):
        return np.linalg.norm(X, axis=1) / np.sqrt(X.shape[1])

    # (a) phân phối giá trị ở đầu vào: thô / scale RMS / z-score (thống kê fit trên train fold 0)
    try:
        ev_in = []
        P = plt()
        fig, axes = P.subplots(1, 3, figsize=(15, 3.8))
        for ax, nm in zip(axes, ["none", "scale", "zscore"], strict=True):
            Xt, Xv = prep(ctx, {"mods": ["TXT", "VIS"], "norm": nm}, sp0["train"])
            t, v = Xt[sp0["test"]], Xv[sp0["test"]]
            ev_in.append({"chuẩn hoá": nm, "RMS/chiều text": rms(t).mean(), "RMS/chiều hình": rms(v).mean(),
                          "hình/text RMS": rms(v).mean() / rms(t).mean(),
                          "std/chiều hình/text": v.std(0).mean() / t.std(0).mean(),
                          "|max| hình/text": np.abs(v).max() / np.abs(t).max()})
            bins = np.linspace(0, max(rms(t).max(), rms(v).max()), 50)
            ax.hist(rms(t), bins, alpha=.6, label="text")
            ax.hist(rms(v), bins, alpha=.6, label="hình")
            ax.set_title(f"đầu vào: {nm}")
            ax.set_xlabel("RMS mỗi video")
            ax.legend()
        ctx.savefig(fig, "rq1_scale_hist.png")
        ctx.show(pd.DataFrame(ev_in).set_index("chuẩn hoá").round(3), "rq1_scale_inputs.csv")
    except FeatureUnavailable as e:
        logger.warning("bỏ (a) thang đo đầu vào: {}", e)

    # (b) đóng góp của mỗi modality vào lớp ẩn đầu: ||W_hình·x_hình|| / ||W_text·x_text|| (phải train lại)
    if cfg.allow_train:
        ev_mod = []
        for name in [base, "B1 scale RMS + concat", "B2 z-score + concat"]:
            for f, sp in enumerate(ctx.folds["video"]):
                o = fit_predict(ctx, R1[name], sp, cfg.seeds[0], return_model=True)
                W = o["model"].net[0].weight.detach().float().cpu().numpy()
                dt = o["Xs"][0].shape[1]
                ht = o["Xs"][0][sp["test"]] @ W[:, :dt].T
                hv = o["Xs"][1][sp["test"]] @ W[:, dt:].T
                nt, nv = np.linalg.norm(ht, axis=1).mean(), np.linalg.norm(hv, axis=1).mean()
                ev_mod.append({"exp": name, "fold": f, "||W·x|| text": nt, "||W·x|| hình": nv,
                               "hình/text (lớp 1)": nv / nt,
                               "||W|| hình/text": np.linalg.norm(W[:, dt:]) / np.linalg.norm(W[:, :dt])})
                del o
        ev = pd.DataFrame(ev_mod).groupby("exp", sort=False).agg(["mean", "std"]).drop(columns="fold")
        ctx.show(ev.round(3), "rq1_scale_contribution.csv")
    else:
        logger.info("bỏ (b) đóng góp lớp ẩn đầu: cần train lại (allow_train=False)")

    # (c) sau khi chiếu (TwoTower): độ lớn zt, zv trước LayerNorm
    names = [n for n in d_names if (n, "video") in ctx.store]
    if names:
        def mean_norm(n, k):
            return np.mean([np.linalg.norm(fo["ex_te"][k], axis=1).mean() for fo in ctx.store[(n, "video")]["folds"]])

        ev_z = pd.DataFrame({n: {"||zt||": mean_norm(n, "zt"), "||zv||": mean_norm(n, "zv")} for n in names}).T
        ev_z["zv/zt"] = ev_z["||zv||"] / ev_z["||zt||"]
        ctx.show(ev_z.round(3), "rq1_scale_projected.csv")


def norm_factorial(ctx: Ctx, lam: float) -> None:
    from scipy.stats import wilcoxon

    base, schemes = ctx.cfg.base, ctx.cfg.schemes
    nn_ = specs.norm_names(base, lam)
    run_specs(ctx, {name: spec for name, spec in nn_.values()})
    archs = list(specs.norm_arch(base, lam))
    r = ctx.store.all_rows()
    fact = []
    for scheme in schemes:
        rs = r[r["scheme"] == scheme]
        piv = rs.pivot_table(index=["fold", "seed"], columns="exp", values="macro")
        for arch in archs:
            if any(nn_[(arch, nm)][0] not in piv for nm in specs.NORMS):
                logger.warning("thiếu kết quả cho kiến trúc {} [{}], bỏ dòng này", arch, scheme)
                continue
            row = {"scheme": scheme, "kiến trúc": arch}
            for nm in specs.NORMS:
                row["macro " + nm] = piv[nn_[(arch, nm)][0]].mean()
            for nm in ("scale", "zscore"):  # so với KHÔNG hiệu chỉnh, cùng kiến trúc, cặp (fold, seed)
                d = (piv[nn_[(arch, nm)][0]] - piv[nn_[(arch, "none")][0]]).dropna()
                row[f"Δ {nm}−none"] = d.mean()
                row[f"p {nm}"] = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                row[f"thắng fold {nm}"] = "%d/%d" % ((d.groupby(level=0).mean() > 0).sum(),  # noqa: UP031
                                                     d.index.get_level_values(0).nunique())
            fact.append(row)
    if not fact:
        return
    fact = pd.DataFrame(fact).set_index(["scheme", "kiến trúc"])
    sch = list(dict.fromkeys(fact.index.get_level_values(0)))
    for nm in ("scale", "zscore"):
        fact[f"p {nm} Holm"] = np.concatenate([holm(fact.loc[s, f"p {nm}"].values) for s in sch])
    ctx.show(fact.round(4), "rq1_norm_factorial.csv")

    P = plt()
    fig, axes = P.subplots(1, len(sch), figsize=(6 * len(sch), 4), sharey=True)
    for ax, scheme in zip(np.atleast_1d(axes), sch, strict=True):
        f_ = fact.loc[scheme]
        x = np.arange(len(f_))
        for k, nm in enumerate(specs.NORMS):
            ax.bar(x + (k - 1) * 0.27, f_["macro " + nm], 0.27, label=nm)
        ax.set_xticks(x)
        ax.set_xticklabels(f_.index, rotation=25, ha="right", fontsize=8)
        ax.set_ylim(f_[["macro " + n for n in specs.NORMS]].values.min() - 0.05, None)
        ax.set_title(f"CV theo {scheme}")
        ax.set_ylabel("macro-F1")
    np.atleast_1d(axes)[0].legend(title="chuẩn hoá đầu vào")
    ctx.savefig(fig, "rq1_norm_factorial.png")


def run(ctx: Ctx):
    cfg = ctx.cfg
    R1 = specs.rq1(cfg.base, cfg.lambdas)
    run_specs(ctx, R1)
    tables(ctx, list(R1), "rq1_%s.csv")

    d_names = ["D0 TwoTower λ=0"] + [specs.d_name(lam) for lam in cfg.lambdas]
    align_table(ctx, d_names, "rq1_align_diag.csv")
    lam = specs.best_lambda(ctx)

    scale_evidence(ctx, R1, d_names)

    PROJ = specs.proj(lam)
    run_specs(ctx, PROJ)
    proj_table = [cfg.base, "D0 TwoTower λ=0", specs.d_name(lam)] + list(PROJ)
    tables(ctx, proj_table, "rq1_proj_depth_%s.csv")
    align_table(ctx, proj_table[1:], "rq1_proj_depth_align.csv")

    norm_factorial(ctx, lam)
