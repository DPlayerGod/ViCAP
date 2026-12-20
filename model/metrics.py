"""Metric và quy tắc quyết định (cell 22, 25, 61 của notebook; Hamming Loss của chương 5).

- ``decide``: ngưỡng chung, ``at_least_one`` = video không nhãn nào vượt ngưỡng thì lấy nhãn xác suất cao nhất.
- ``decide_rule``: luật Others (Others = 1 khi và chỉ khi không nhãn nội dung nào vượt ngưỡng).
- ``tune_global``: một ngưỡng chung cho mọi nhãn, chọn trên lưới 0,05–0,95 theo macro-F1 của val.
- ``macro_p``: macro-F1 chỉ trên các nhãn **có mặt** trong tập đánh giá (fold theo creator có thể thiếu nhãn).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def macro(Yt, Yp) -> float:
    return f1_score(Yt, Yp, average="macro", zero_division=0)


def micro(Yt, Yp) -> float:
    return f1_score(Yt, Yp, average="micro", zero_division=0)


def macro_p(Yt, D) -> float:
    return f1_score(Yt, D, labels=np.where(Yt.sum(0) > 0)[0], average="macro", zero_division=0)


def fast_macro(Yt, D) -> float:
    """Bằng ``macro_p`` (chỉ nhãn có mặt, zero_division=0) nhưng nhanh, để chạy bootstrap."""
    tp = (Yt * D).sum(0)
    den = 2 * tp + ((1 - Yt) * D).sum(0) + (Yt * (1 - D)).sum(0)
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)
    return float(f1[Yt.sum(0) > 0].mean())


def mean_ap(Yt, Pt) -> float:
    """macro-AP: không phụ thuộc ngưỡng (kiểu YouTube-8M / 3MASSIV)."""
    keep = Yt.sum(0) > 0
    return float(np.mean(average_precision_score(Yt[:, keep], Pt[:, keep], average=None)))


def hamming(Yt, D) -> float:
    """Tỉ lệ quyết định có/không sai trên mọi (video, nhãn)."""
    return float((np.asarray(Yt).astype(int) != np.asarray(D).astype(int)).mean())


def exact_match(Yt, D) -> float:
    return float((np.asarray(Yt).astype(int) == np.asarray(D).astype(int)).all(1).mean())


def decide(P, th, at_least_one: bool = False):
    pred = (P >= th).astype(int)
    if at_least_one:
        empty = pred.sum(1) == 0
        pred[empty, P[empty].argmax(1)] = 1
    return pred


def decide_rule(P, th, others_j: int):
    pred = (P >= th).astype(int)
    content = [j for j in range(P.shape[1]) if j != others_j]
    pred[:, others_j] = (pred[:, content].sum(1) == 0).astype(int)
    return pred


def decide_mode(P, th, mode: str, others_j: int | None = None):
    return decide_rule(P, th, others_j) if mode == "rule" else decide(P, th, True)


def tune_global(Yv, Pv, grid=GRID, mode: str = "global", others_j: int | None = None):
    """Một ngưỡng chung cho mọi nhãn, chọn theo val macro-F1."""
    t = grid[int(np.argmax([macro(Yv, decide_mode(Pv, np.full(Yv.shape[1], t), mode, others_j)) for t in grid]))]
    return np.full(Yv.shape[1], t)


def tune_thresholds(Yv, Pv, grid=GRID):
    """Ngưỡng riêng từng nhãn (chỉ để so sánh; luận văn dùng ngưỡng chung)."""
    th = np.full(Yv.shape[1], 0.5)
    for j in range(Yv.shape[1]):
        if Yv[:, j].sum() > 0:
            scores = [f1_score(Yv[:, j], Pv[:, j] >= t, zero_division=0) for t in grid]
            th[j] = grid[int(np.argmax(scores))]
    return th


def score(Yv, Pv, Yt, Pt):
    """Ngưỡng chung tune trên val, rồi macro / micro / mAP trên test (một lần chạy của một fold)."""
    th = tune_global(Yv, Pv)
    D = decide(Pt, th, True)
    return th, {"macro": macro_p(Yt, D), "micro": micro(Yt, D), "mAP": mean_ap(Yt, Pt),
                "val_macro": macro_p(Yv, decide(Pv, th, True)), "th": float(th[0])}
