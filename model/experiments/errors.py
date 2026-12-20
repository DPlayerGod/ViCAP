"""Phân tích lỗi của FINAL (cell 46–48).

- Per-label và cặp nhãn hay nhầm (OOF CV theo video), heatmap nhầm nhãn.
- Per-label theo creator mới (F1 TB fold và F1 OOF gộp).
- Rà soát nhãn khó (F1 TB fold CV creator < 0,70): chẩn đoán nguyên nhân + danh sách FN / FP.

OOF ở đây là xác suất **trung bình 3 seed** (hàm ``oof``), nên cao hơn một chút so với macro-F1 của bảng tổng hợp
(TB 15 lần chạy riêng lẻ). Dùng để phân tích lỗi, không thay số chính.

``hard_labels_videos.csv`` có username, caption và link video: dữ liệu riêng tư, chỉ nằm trong ``work_dir``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from model import specs
from model.experiments._util import need, plt
from model.metrics import decide, sig, tune_global
from model.store import oof

if TYPE_CHECKING:
    from model.context import Ctx

HARD_F1 = 0.70  # nhãn có F1 TB fold (CV creator) dưới mức này được coi là khó
NEAR = (0.25, 0.50)  # FN có p trong khoảng này: có thể lấy lại bằng ngưỡng riêng


def vc_stable(x) -> pd.Series:
    """``value_counts`` sắp như pandas 2 (bản trên Kaggle): đếm theo thứ tự xuất hiện rồi
    ``sort_values`` mặc định (quicksort). pandas 3 xếp các số bằng nhau khác thứ tự."""
    return pd.Series(x).value_counts(sort=False).sort_values(ascending=False)


def confusion_counts(Yt: np.ndarray, D: np.ndarray) -> np.ndarray:
    """C[i, j] = số video có nhãn i bị BỎ SÓT i và bị gán THỪA j."""
    L = Yt.shape[1]
    C = np.zeros((L, L))
    for i in range(L):
        miss_i = (Yt[:, i] == 1) & (D[:, i] == 0)
        for j in range(L):
            if j != i:
                C[i, j] = (miss_i & (D[:, j] == 1) & (Yt[:, j] == 0)).sum()
    return C


def confusion_plot(ctx: Ctx, C: np.ndarray, Yt: np.ndarray, title: str, fname: str) -> None:
    labels, L = ctx.data.label_list, ctx.data.L
    fig, ax = plt().subplots(figsize=(9, 8))
    im = ax.imshow(C / np.clip(Yt.sum(0)[:, None], 1, None), cmap="Reds")
    ax.set_xticks(range(L))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(L))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("bị đoán thành")
    ax.set_ylabel("nhãn thật bị sót")
    fig.colorbar(im, fraction=0.046)
    ax.set_title(title, fontsize=9)
    ctx.savefig(fig, fname)


def per_label_video(ctx: Ctx, final: str) -> None:
    Y, L, labels = ctx.data.Y, ctx.data.L, ctx.data.label_list
    R_e, P_e, D_e = oof(ctx, final, "video")
    _, _, D_a = oof(ctx, ctx.cfg.base, "video")  # cùng thứ tự video (cùng fold)
    Yt = Y[R_e]
    perl = pd.DataFrame({
        "n": Yt.sum(0).astype(int),
        "P": precision_score(Yt, D_e, average=None, zero_division=0),
        "R": recall_score(Yt, D_e, average=None, zero_division=0),
        "F1": f1_score(Yt, D_e, average=None, zero_division=0),
        "F1 A": f1_score(Yt, D_a, average=None, zero_division=0),
        "AP": [average_precision_score(Yt[:, j], P_e[:, j]) if Yt[:, j].sum() else np.nan for j in range(L)]},
        index=labels)
    perl["Δ F1 vs A"] = perl["F1"] - perl["F1 A"]
    ctx.show(perl.sort_values("n", ascending=False).round(3), "error_per_label.csv")

    C = confusion_counts(Yt, D_e)
    cols = ["nhãn thật (bị sót)", "bị đoán thành", "số video", "% video nhãn thật"]
    pairs = pd.DataFrame([(labels[i], labels[j], int(C[i, j]), C[i, j] / max(Yt[:, i].sum(), 1))
                          for i in range(L) for j in range(L) if C[i, j] > 0], columns=cols)
    pairs = pairs.sort_values("số video", ascending=False)
    ctx.show(pairs.head(15).round(3).reset_index(drop=True), "error_confused_pairs.csv")
    confusion_plot(ctx, C, Yt, f"Nhầm nhãn (tỉ lệ trên số video có nhãn thật) — {final}", "error_confusion.png")


def per_label(ctx: Ctx, name: str, scheme: str) -> pd.DataFrame:
    Y, L, C = ctx.data.Y, ctx.data.L, ctx.data.creator
    R, P, D = oof(ctx, name, scheme)
    Yt = Y[R]
    F = []
    for sp, fo in zip(ctx.folds[scheme], ctx.store[(name, scheme)]["folds"], strict=True):
        yt = Y[sp["test"]]
        d = decide(sig(fo["Lt"]), tune_global(Y[sp["val"]], sig(fo["Lv"])), True)
        f = f1_score(yt, d, average=None, zero_division=0).astype(float)
        f[yt.sum(0) == 0] = np.nan  # nhãn vắng trong test fold này -> bỏ, không tính là 0
        F.append(f)
    F = np.array(F)
    return pd.DataFrame({"n video": Yt.sum(0).astype(int),
                         "n kênh": [len(set(C[R][Yt[:, j] == 1])) for j in range(L)],
                         "số fold có nhãn": (~np.isnan(F)).sum(0),
                         "F1 (TB fold)": np.nanmean(F, 0),
                         "F1 (OOF gộp)": f1_score(Yt, D, average=None, zero_division=0),
                         "AP": [average_precision_score(Yt[:, j], P[:, j]) for j in range(L)]},
                        index=ctx.data.label_list)


def hard_labels(ctx: Ctx, final: str) -> None:
    df, Y, C, labels = ctx.data.df, ctx.data.Y, ctx.data.creator, ctx.data.label_list
    L_ = np.array(labels)
    R, P, D = oof(ctx, final, "creator")
    pos = {r: k for k, r in enumerate(R)}
    YR, D = Y[R].astype(int), D.astype(int)
    VID_ = np.array(ctx.data.vids)
    asr_words = np.array([len(str(t).split()) for t in df["transcript_raw"].values])
    cap = df["caption_hashtag"].astype(str).values

    def fold_stats(j):
        out = []
        for f, sp in enumerate(ctx.folds["creator"]):
            te = np.array(sp["test"])
            yt = Y[te, j].astype(int)
            d = D[[pos[r] for r in te], j]
            if yt.sum() == 0:
                continue
            out.append((f, int(yt.sum()), f1_score(yt, d, zero_division=0)))
        return out

    summ, vids = [], []
    for j, lab in enumerate(labels):
        fs = fold_stats(j)
        f1_fold = np.mean([x[2] for x in fs]) if fs else np.nan
        if not (f1_fold < HARD_F1):
            continue
        yt, d, p = YR[:, j], D[:, j], P[:, j]
        tp, fn, fp = (yt == 1) & (d == 1), (yt == 1) & (d == 0), (yt == 0) & (d == 1)
        n = int(yt.sum())
        worst = min(fs, key=lambda x: x[2])
        top_fold_share = max(x[1] for x in fs) / n
        fn_to = pd.Series(D[fn].sum(0), index=labels).drop(lab).sort_values(ascending=False)
        fp_from = pd.Series(YR[fp].sum(0), index=labels).drop(lab).sort_values(ascending=False)
        fp_ch = vc_stable(C[R][fp])
        fn_ch = vc_stable(C[R][fn])
        near = int(((p >= NEAR[0]) & (p < NEAR[1]) & fn).sum())
        no_asr = int((asr_words[R] <= 5)[fn].sum())
        f1_oof = f1_score(yt, d, zero_division=0)

        reasons = []
        if f1_oof - f1_fold >= 0.08:
            reasons.append("nhiễu fold (fold ít video kéo TB xuống)")
        if top_fold_share >= 0.5:
            reasons.append("fold lệch (%.0f%% video ở 1 fold)" % (100 * top_fold_share))  # noqa: UP031
        if fp.sum() and fp_ch.iloc[0] / fp.sum() >= 0.25:
            reasons.append(f"FP dồn vào kênh {fp_ch.index[0]}")
        if fn.sum() and fn_ch.iloc[0] / fn.sum() >= 0.30:
            reasons.append(f"FN dồn vào kênh {fn_ch.index[0]}")
        if fn.sum() and near / fn.sum() >= 0.30:
            reasons.append("ngưỡng (nhiều FN sát ngưỡng)")
        if fn.sum() and no_asr / fn.sum() >= 0.30:
            reasons.append("thiếu lời nói ở FN")
        if fn.sum() and fn_to.iloc[0] / fn.sum() >= 0.35:
            reasons.append(f"lẫn với {fn_to.index[0]}")
        if not reasons:
            reasons.append("ranh giới rải rác, xem lại định nghĩa nhãn")

        summ.append(dict(
            nhan=lab, n_video=n, n_kenh=len(set(C[R][yt == 1])),
            F1_TB_fold=f1_fold, F1_OOF_gop=f1_oof,
            P_OOF=precision_score(yt, d, zero_division=0), R_OOF=recall_score(yt, d, zero_division=0),
            TP=int(tp.sum()), FN=int(fn.sum()), FP=int(fp.sum()),
            fold_te_nhat="fold %d: %d video, F1 %.2f" % worst,  # noqa: UP031
            ty_le_fold_lon_nhat=top_fold_share,
            FN_doan_thanh=", ".join(f"{k} {v}" for k, v in fn_to[fn_to > 0].head(3).items()),
            FP_that_ra_la=", ".join(f"{k} {v}" for k, v in fp_from[fp_from > 0].head(3).items()),
            FP_kenh_nhieu_nhat=", ".join(f"{k} {v}" for k, v in fp_ch.head(2).items()),
            FN_kenh_nhieu_nhat=", ".join(f"{k} {v}" for k, v in fn_ch.head(2).items()),
            FN_sat_nguong=near, FN_khong_ASR=no_asr,
            chan_doan="; ".join(reasons)))

        for kind, m in (("FN", fn), ("FP", fp)):
            k = np.where(m)[0]
            idx = R[k]
            vids.append(pd.DataFrame({
                "nhan_dang_xet": lab, "loai": kind, "video_id": VID_[idx], "creator": C[idx],
                "nhan_that": ["|".join(L_[YR[i] == 1]) for i in k],
                "du_doan": ["|".join(L_[D[i] == 1]) for i in k],
                "p": p[k].round(2), "co_asr": asr_words[idx] > 5, "caption": cap[idx]}))

    if not summ:
        logger.info("Không có nhãn nào F1 TB fold < {:.2f}", HARD_F1)
        return
    S = pd.DataFrame(summ).sort_values("F1_TB_fold").set_index("nhan")
    V = pd.concat(vids, ignore_index=True)
    V["link"] = "https://www.tiktok.com/@" + V["creator"].astype(str) + "/video/" + V["video_id"].astype(str)
    ctx.show(S.round(3), "hard_labels_summary.csv")
    V.sort_values(["nhan_dang_xet", "loai", "creator"]).to_csv(ctx.path("hard_labels_videos.csv"), index=False,
                                                              encoding="utf-8-sig")
    ctx.written.append("hard_labels_videos.csv")
    logger.info("hard_labels_videos.csv: {} dòng (FN/FP của {} nhãn)", len(V), len(S))


def run(ctx: Ctx):
    final, base = specs.resolve_final(ctx), ctx.cfg.base
    need(ctx, final, base, schemes=("video", "creator"))
    per_label_video(ctx, final)

    pc = per_label(ctx, final, "creator")
    pc["F1 F6 creator"] = per_label(ctx, base, "creator")["F1 (TB fold)"]
    pc["F1 P1 video"] = per_label(ctx, final, "video")["F1 (TB fold)"]
    pc["Giảm so với video"] = pc["F1 (TB fold)"] - pc["F1 P1 video"]
    ctx.show(pc.sort_values("F1 (TB fold)").round(3), "error_per_label_creator.csv")

    hard_labels(ctx, final)
