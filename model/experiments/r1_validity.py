"""17.1 Đợt 1: kiểm tra tính hợp lệ + 5 việc trên OOF CV creator (cell 61–62).

(a) video gần trùng giữa hai creator khác nhau (cần embedding ``VIS``, ``T_cap``);
(b) luật loại trừ Others; (c) macro-F1 theo loại video kèm CI bootstrap; (d) hồ sơ creator theo số video và P1 so
với concat; (e) bootstrap các so sánh chính, kể cả với zero-shot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import f1_score

from model import specs
from model.experiments import rq5_profile, zeroshot
from model.experiments._util import fold_of, need
from model.experiments.rq4_calibration import cal_for
from model.features.cache import FeatureUnavailable
from model.metrics import fast_macro, macro_p
from model.stats import Bootstrap
from model.store import oof, oof_dec

if TYPE_CHECKING:
    from model.context import Ctx


def check_oof(ctx: Ctx, bs: Bootstrap, p1: str) -> None:
    chk = oof(ctx, p1, "creator")
    D = oof_dec(ctx, p1)
    assert (chk[0] == bs.R_ALL).all() and (D == chk[2]).all(), "oof_dec lệch oof()"
    assert abs(fast_macro(bs.Y_R, D) - macro_p(bs.Y_R, D)) < 1e-9, "fast_macro lệch macro_p"
    logger.info("P1 = {} | OOF CV creator: {} video, {} creator | macro-F1 OOF {:.4f}", p1, len(bs.R_ALL),
                len(set(bs.CRE_R)), fast_macro(bs.Y_R, D))


def near_duplicates(ctx: Ctx, bs: Bootstrap, names: list[str]) -> None:
    Y, EL, C, ids, labels = ctx.data.Y, ctx.data.EL, ctx.data.creator, ctx.data.ids, ctx.data.label_list
    dup_th = ctx.cfg.dup_th
    VIS, T_cap = ctx.feat.get("VIS"), ctx.feat.get("T_cap")

    def nz(X):
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)

    Sv = nz(VIS[EL]) @ nz(VIS[EL]).T
    St = nz(T_cap[EL]) @ nz(T_cap[EL]).T
    f_of = fold_of(ctx, "creator")
    cre_el, fold_el = C[EL], f_of[EL]
    for th in (0.95, dup_th, 0.99):
        a, b = np.where(np.triu(Sv >= th, 1))
        k = cre_el[a] != cre_el[b]
        logger.info("cos hình ≥ {:.2f}: {} cặp khác creator, trong đó {} cặp nằm ở hai fold khác nhau", th, k.sum(),
                    (k & (fold_el[a] != fold_el[b])).sum())
    a, b = np.where(np.triu(Sv >= dup_th, 1))
    k = cre_el[a] != cre_el[b]
    a, b = a[k], b[k]
    lab = np.array(labels)
    dup = pd.DataFrame({"video A": ids[EL[a]], "creator A": cre_el[a], "video B": ids[EL[b]], "creator B": cre_el[b],
                        "cos hình": Sv[a, b].round(4), "cos caption": St[a, b].round(4),
                        "khác fold": fold_el[a] != fold_el[b],
                        "nhãn A": ["|".join(lab[Y[EL[x]] == 1]) for x in a],
                        "nhãn B": ["|".join(lab[Y[EL[x]] == 1]) for x in b]}).sort_values("cos hình", ascending=False)
    ctx.show(dup.head(30), "r1_near_duplicates.csv")
    dup.to_csv(ctx.path("r1_near_duplicates_all.csv"), index=False, encoding="utf-8-sig")
    ctx.written.append("r1_near_duplicates_all.csv")
    bad = set(EL[a[fold_el[a] != fold_el[b]]]) | set(EL[b[fold_el[a] != fold_el[b]]])
    keep = np.where(~np.isin(bs.R_ALL, list(bad)))[0]
    sens = pd.DataFrame([{"exp": n, "macro OOF (tất cả)": fast_macro(bs.Y_R, oof_dec(ctx, n)),
                          f"macro OOF (bỏ {len(bad)} video gần trùng khác fold)":
                              fast_macro(bs.Y_R[keep], oof_dec(ctx, n)[keep])} for n in names]).set_index("exp")
    ctx.show(sens.round(4), "r1_near_duplicates_effect.csv")


def others_rule(ctx: Ctx, bs: Bootstrap, names: list[str]) -> None:
    j_o, Y_R = ctx.data.others_j, bs.Y_R
    rows, DEC = [], {}
    for n in names:
        for mode in ("global", "rule"):
            D = DEC[(n, mode)] = oof_dec(ctx, n, mode)
            tp = int((Y_R[:, j_o] * D[:, j_o]).sum())
            rows.append({"exp": n, "quy tắc": mode, "macro-F1": fast_macro(Y_R, D),
                         "F1 Others": f1_score(Y_R[:, j_o], D[:, j_o], zero_division=0),
                         "P Others": tp / max(D[:, j_o].sum(), 1), "R Others": tp / max(Y_R[:, j_o].sum(), 1),
                         "số video đoán Others": int(D[:, j_o].sum()),
                         "Others kèm nhãn khác": int(((D[:, j_o] == 1) & (D.sum(1) > 1)).sum()),
                         "nhãn/video": D.sum(1).mean()})
    ctx.show(pd.DataFrame(rows).set_index(["exp", "quy tắc"]).round(4), "r1_others_rule.csv")
    ctx.show(pd.DataFrame([{"exp": n, **bs.boot(DEC[(n, "rule")], DEC[(n, "global")])} for n in names]
                          ).set_index("exp"), "r1_others_rule_boot.csv")


def by_media_type(ctx: Ctx, bs: Bootstrap, p1: str, base: str) -> None:
    df, R_ALL = ctx.data.df, bs.R_ALL
    mt = df["media_type"].values[R_ALL]
    no_speech = (df["transcript_raw"].fillna("").str.strip() == "").values[R_ALL]
    groups = {"tất cả": np.ones(len(R_ALL), bool), "video thường": mt == "video", "slideshow": mt == "slideshow",
              "video có lời nói": (mt == "video") & ~no_speech, "không có transcript": no_speech}
    D_p1, D_base = oof_dec(ctx, p1), oof_dec(ctx, base)
    rows = []
    for g, m in groups.items():
        if m.sum() < 10:
            continue
        pos = np.where(m)[0]
        bp, bd = bs.boot(D_p1, pos=pos), bs.boot(D_p1, D_base, pos=pos)
        rows.append({"nhóm": g, "n video": bp["n video"], "n creator": bp["n creator"], "P1": bp["macro A"],
                     "P1 CI95": bp["CI95"], "concat": bd["macro B"], "Δ P1 − concat": bd["Δ = A − B"],
                     "CI95 Δ": bd["CI95 Δ"]})
    ctx.show(pd.DataFrame(rows).set_index("nhóm"), "r1_by_media_type.csv")


def profiles(ctx: Ctx, names: list[str], p1: str, base: str) -> None:
    cfg, Y, L = ctx.cfg, ctx.data.Y, ctx.data.L
    S = rq5_profile.setup(ctx)
    R_ALL = np.concatenate([sp["test"] for sp in ctx.folds["creator"]])

    def prof_sources(n):
        H = np.full((len(ctx.data.df), L), np.nan)
        H[R_ALL] = oof_dec(ctx, n)
        return {"TB xác suất": cal_for(ctx, n, "creator")["none"], "đếm nhãn cứng": H}

    PSRC = {n: prof_sources(n) for n in names}

    def bin_of(k):
        return "3–4 video" if k < 5 else ("5–9 video" if k < 10 else "≥10 video")

    prow = []
    for c, rows_c in S.by_creator.items():
        if len(rows_c) < 3:
            continue
        t = S.prof(Y, rows_c)
        for n, srcs in PSRC.items():
            for s, M in srcs.items():
                prow.append({"exp": n, "cách gộp": s, "nhóm": bin_of(len(rows_c)), "creator": c,
                             **rq5_profile.compare(S.prof(M, rows_c), t)})
    prow = pd.DataFrame(prow)
    agg = prow.groupby(["nhóm", "exp", "cách gộp"]).agg(n_creator=("creator", "nunique"), top1=("top1", "mean"),
                                                         MAE=("MAE", "mean"), cos=("cos", "mean"))
    ctx.show(agg.round(3), "r1_profile_by_size.csv")
    piv = prow[prow["cách gộp"] == "TB xác suất"].pivot_table(index="creator", columns="exp", values="MAE")
    if p1 in piv and base in piv and p1 != base:
        logger.info("MAE hồ sơ (TB xác suất), từng creator: P1 tốt hơn concat ở {}/{} creator",
                    (piv[p1] < piv[base]).sum(), len(piv))

    KS2 = [k for k in (1, 3, 5, 10) if k <= S.K_MIN]
    rng2 = np.random.default_rng(cfg.seed)
    st = []
    for ci, rows_c in enumerate(S.big):
        t = S.prof(Y, rows_c)
        for k in KS2:
            for _ in range(cfg.n_resample):
                sub = rng2.choice(rows_c, k, replace=False)
                for n, srcs in PSRC.items():
                    for s, M in srcs.items():
                        st.append({"exp": n, "cách gộp": s, "k": k, "creator": ci,
                                   **rq5_profile.compare(S.prof(M, sub), t)})
    st = pd.DataFrame(st)
    cur = st.groupby(["exp", "cách gộp", "k", "creator"])[["top1", "MAE"]].mean().groupby(
        ["exp", "cách gộp", "k"]).mean()
    ctx.show(cur["top1"].unstack("k").round(3), "r1_profile_stability_top1.csv")
    ctx.show(cur["MAE"].unstack("k").round(4), "r1_profile_stability_mae.csv")


def main_boot(ctx: Ctx, bs: Bootstrap, p1: str, base: str) -> None:
    bs.table([(p1, base), (p1, "T text-only (T2)"), (p1, "V vision-only (V2)"),
              (base, "T text-only (T2)"), (base, "V vision-only (V2)")], "r1_boot_main.csv")
    got = ctx.shared.get("zs")
    got = (got[0], got[1]) if got else zeroshot.predictions(ctx)
    if got is None or not len(got[0]):
        return
    R_zs, D_zs = got
    pos_of_R = {r: k for k, r in enumerate(bs.R_ALL)}
    pos_zs = np.array([pos_of_R[r] for r in R_zs])
    D_p1 = oof_dec(ctx, p1)
    D_q = np.zeros_like(D_p1)
    D_q[pos_zs] = D_zs
    ctx.show(pd.DataFrame([{"A": p1, "B": "Zero-shot " + zeroshot.model_short(ctx.cfg),
                            **bs.boot(D_p1, D_q, pos=pos_zs)}]).set_index(["A", "B"]), "r1_boot_zeroshot.csv")


def run(ctx: Ctx):
    cfg = ctx.cfg
    if not cfg.run_r1:
        return "bỏ qua: run_r1=False"
    p1, base = specs.resolve_final(ctx), cfg.base
    need(ctx, p1, base)
    bs = Bootstrap(ctx)
    check_oof(ctx, bs, p1)
    names = list(dict.fromkeys([p1, base]))
    try:
        near_duplicates(ctx, bs, names)
    except FeatureUnavailable as e:
        logger.warning("bỏ (a) video gần trùng: {}", e)
    if ctx.data.others_j is not None:
        others_rule(ctx, bs, names)
    by_media_type(ctx, bs, p1, base)
    profiles(ctx, names, p1, base)
    main_boot(ctx, bs, p1, base)
